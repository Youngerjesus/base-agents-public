"""검증된 도구 호출과 핸들러 사이의 동기 승인 경계."""

from collections.abc import Callable
import json
import os
from pathlib import Path
from time import monotonic

from .context import ApprovalState, Decision, Policy
from .detection.patterns import inspect_command
from .prompt import Answer, Request, describe
from ..agent.turn_observer_lifecycle import current_turn
from ..tools.registry import InvalidToolArguments
from ..tools.builtin.files.guards import file_snapshot, path_key, protected

WRITES = {"write_file", "patch"}


class Refused(Exception):
    """실행하지 않은 호출을 같은 ID의 결과로 돌려준다."""

    def __init__(self, cause):
        self.cause = cause
        super().__init__(cause)


def _tree_snapshot(root: Path, excluded: os.stat_result | None) -> tuple:
    """셸의 대상 추론 대신 승인 시점의 작업 트리 메타데이터를 비교한다."""
    def fail(error):
        raise error

    state = []
    for _, dirs, files, fd in os.fwalk(root, onerror=fail):
        dirs.sort()
        for name in [".", *sorted(files)]:
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if excluded is not None and os.path.samestat(info, excluded):
                continue
            state.append((name, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
        dirs[:] = [d for d in dirs if not d.startswith(".")]
    return tuple(state)


def _emit(event, **fields):
    if observer := current_turn.get():
        observer.tool_event(event, **fields)


class ApprovalGate:
    def __init__(self, root: Path, policy: Policy, prompt: Callable[[Request], Answer] | None = None,
                 *, excluded: os.stat_result | None = None):
        self.skills = None
        self.memory = None
        self.protect_skills = False
        self.excluded = excluded
        self.policy = policy
        self.prompt = prompt
        self.state = ApprovalState(root.resolve(), policy.mode == "yolo")

    def reset(self):
        self.state = ApprovalState(self.state.root, self.policy.mode == "yolo")

    def evaluate(self, name, args):
        rule = self.policy.rule(name)
        if rule == "deny":
            return Decision.DENY, "tool_rule"
        if name == "memory":
            if not self.memory:
                return Decision.DENY, "tool_rule"
            if self.memory.enabled or rule == "ask":
                return Decision.HUMAN, "memory"
        if name == "skill_manage":
            return Decision.HUMAN, "skills"
        if name in WRITES and self.protect_skills and path_key(args["path"]).split("/")[0] == "skills":
            if self.skills and self.skills.ledger and self.skills.ledger.protected(args["path"]):
                return Decision.DENY, "tool_rule"
            if self.policy.tools.get("skill_manage") == "deny":
                return Decision.DENY, "tool_rule"
            return Decision.HUMAN, "skills"
        kind, reason = Decision.ALLOW, "normal"
        if name == "terminal":
            kind, reason = inspect_command(args["command"], self.policy.deny)
            if kind == Decision.DENY:
                return kind, reason
        if name in WRITES and protected(args["path"], self.policy.protected_files):
            return Decision.HUMAN, "protected"
        if rule == "ask":
            return Decision.HUMAN, "tool_rule"
        if self.state.yolo and kind == Decision.ASK:
            return Decision.ALLOW, "yolo"
        return kind, reason

    def _snapshot(self, name, args):
        if name == "skill_manage":
            from ..tools.skill_manager_batch import prepare
            if not self.skills or not self.skills.trusted:
                raise PermissionError("프로젝트 스킬 쓰기가 허용되지 않았습니다")
            return prepare(self.skills, args["operations"])
        if self.skills and name in ("skills_list", "skill_view"):
            return self.skills.snapshot(name, args)
        if name in WRITES or name == "read_file":
            return file_snapshot(self.state.root, args["path"])
        if name in ("terminal", "search_files", "run_tests"):
            return _tree_snapshot(self.state.root, self.excluded)
        return ()

    def execution_started(self):
        _emit("ExecutionStarted")

    def authorize(self, name: str, args: dict, *, expected_batch=None) -> dict | None:
        """변경안을 승인한 경우 그때 계산한 파일 묶음을 핸들러에 넘긴다."""
        state = self.state
        key = (name, json.dumps(args, sort_keys=True))
        kind, reason = self.evaluate(name, args)
        if kind == Decision.DENY:
            _emit("PermissionEvaluated", decision=kind, reason=reason)
            raise PermissionError(f"정책상 실행 금지 ({reason})")

        # 셸은 임의 파일을 변경할 수 있어 거부된 작업을 다른 명령으로 다시 실행하지 않는다.
        path = path_key(args["path"]) if name in WRITES or name == "read_file" else None
        if name == "skill_view" and self.skills:
            path = self.skills.read_key(args)
        if state.blocks_retry(name, key, path):
            _emit("PermissionEvaluated", decision="skip", reason="previous_refusal")
            raise Refused("previous_refusal")
        if kind == Decision.ALLOW:
            _emit("PermissionEvaluated", decision=kind, reason=reason)
            return

        if name == "memory":
            payload = self.memory.prepare(args)
            _emit("PermissionEvaluated", decision=kind, reason=reason)
            answer = self._ask(Request(name, reason, self.memory.describe(payload),
                                       False, self.policy.timeout_seconds))
            if answer == Answer.UNAVAILABLE:
                return {**args, "pending_id": self.memory.stage(payload)}
            if answer != Answer.ONCE:
                state.refused.add(key)
                raise Refused(answer.value)
            return payload

        root = state.root
        snapshot = self._snapshot(name, args)
        batch = snapshot if name == "skill_manage" else None
        if expected_batch is not None and batch != expected_batch:
            raise Refused("changed")
        if batch and any(state.blocks_retry(name, key, p) for p in batch.paths):
            _emit("PermissionEvaluated", decision="skip", reason="previous_refusal")
            raise Refused("previous_refusal")
        if kind == Decision.ASK and key in state.grants:
            if state.grants[key] == snapshot:
                _emit("PermissionEvaluated", decision="allow", reason="session")
                return
            del state.grants[key]
        _emit("PermissionEvaluated", decision=kind, reason=reason)
        detail = (f"작업 폴더  {json.dumps(str(root), ensure_ascii=False)}\n{batch.preview()}"
                  if batch else describe(root, name, args))
        request = Request(name, reason, detail,
                          kind == Decision.ASK, self.policy.timeout_seconds)
        answer = self._ask(request)
        if answer not in (Answer.ONCE, Answer.SESSION):
            state.refused.add(key)
            if name in ("read_file", "skill_view"):
                state.refused_reads.add(path)
            elif path is not None:
                state.refused_paths.add(path)
            if batch:
                state.refused_paths.update(batch.paths)
            if name == "terminal":
                state.shell_refused = True
            raise Refused(answer.value)
        try:
            changed = snapshot != self._snapshot(name, args)
        except (ValueError, OSError, InvalidToolArguments):
            changed = True
        if changed:
            _emit("ApprovalInvalidated", reason="workspace_changed")
            raise Refused("changed")
        if answer == Answer.SESSION:
            state.grants[key] = snapshot
        if batch:
            return {"batch": batch}

    def _ask(self, request: Request) -> Answer:
        _emit("ApprovalRequested")
        start = monotonic()
        answer = Answer.UNAVAILABLE
        try:
            if self.prompt:
                answer = self.prompt(request)
        except (EOFError, OSError):
            answer = Answer.UNAVAILABLE
        except KeyboardInterrupt:
            _emit("ApprovalResolved", answer=Answer.CANCELLED, wait_seconds=monotonic() - start)
            raise
        elapsed = monotonic() - start
        if elapsed >= request.timeout:
            answer = Answer.TIMEOUT
        if not isinstance(answer, Answer) or (answer == Answer.SESSION and not request.session_allowed):
            answer = Answer.DENY
        _emit("ApprovalResolved", answer=answer, wait_seconds=elapsed)
        return answer
