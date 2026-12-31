"""부모의 남은 입력량으로 보고서를 나누고 세션별 원문을 문자 위치로 회수한다."""

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import re

from ...approval.detection.secrets import safe_text
from ...tools.builtin.files.tool import _directory, _open_read
from ...tools.registry import InvalidToolArguments
from ..context_breakdown import estimate
from ..context_engine import ContextEngine
from ..messages import DelegationNotice, History, ToolCall, ToolErrorType, ToolResult
from ..turn_observer_lifecycle import current_turn
from .config import DelegationSettings


def _encode(value):
    return json.dumps(value, ensure_ascii=False)


def _output_size(content):
    # 모델 입력에는 결과 JSON이 다시 문자열로 들어간다. 줄바꿈과 따옴표의 재인코딩도 센다.
    return estimate({"output": content})


def _trace(status, total, sent, identifier):
    if observer := current_turn.get():
        observer.tool_event("SubagentReport", status=status, total=total, sent=sent, subagent_id=identifier)


def _largest_fit(length, fits):
    if fits(length):
        return length
    lo, hi = 0, length
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _excerpt(text: str, n: int) -> str:
    tail = n // 4
    return text[: n - tail] + "…" + (text[-tail:] if tail else "")


def _cost(text: str) -> int:
    # 보고서 문자열은 결과 JSON과 도구 출력 문자열에 두 번 인코딩된다.
    # 각 단계의 바깥 따옴표는 고정 비용에 이미 들어 있다.
    inner = _encode(text)[1:-1]
    return estimate(_encode(inner)[1:-1])


@dataclass
class ReportStore:
    home: Path
    engine: ContextEngine
    settings: DelegationSettings
    page_chars: int
    _session_id: str = ""
    _issued: set[str] = field(default_factory=set)

    @property
    def available(self):
        session = self.engine.session
        if self._session_id != session.session_id:
            self._issued.clear()
            self._session_id = session.session_id
            # 재개할 때도 부모에게 실제로 돌려준 참조만 인정한다. 파일 목록을 권한으로 쓰지 않는다.
            for turn in session.turns.values():
                if isinstance(turn[0], DelegationNotice):
                    self._restore_reports(turn[0].text)
                for call, result in zip(turn, turn[1:]):
                    if (
                        isinstance(call, ToolCall)
                        and call.name == "delegate_task"
                        and isinstance(result, ToolResult)
                        and (result.success or result.error_type == ToolErrorType.SUBAGENT_FAILED)
                    ):
                        self._restore_reports(result.content)
        return bool(self._issued)

    def _restore_reports(self, content):
        for entry in json.loads(content).get("results", ()):
            if "report" in entry:
                self._issued.add(entry["report"].get("id", entry["subagent_id"]))

    @contextmanager
    def _folder(self, create=False):
        if not re.fullmatch("[0-9a-f]{32}", self._session_id):
            raise ValueError("세션 식별자 오류")
        base = os.open(self.home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            with _directory(base, Path("cache/delegation") / self._session_id, create=create) as fd:
                yield fd
        finally:
            os.close(base)

    def _save(self, identifier, text):
        with self._folder(create=True) as fd:
            name = identifier + ".txt"
            raw = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd)
            try:
                with os.fdopen(raw, "w", encoding="utf-8", newline="") as stream:
                    stream.write(text)
            except BaseException:
                os.unlink(name, dir_fd=fd)
                raise

    def read(self, subagent_id: str, offset: int) -> str:
        if (
            not self.available
            or subagent_id not in self._issued
            or not re.fullmatch("sa-[0-9a-f]{32}", subagent_id)
        ):
            raise InvalidToolArguments("현재 세션에서 반환한 보고서 ID를 사용하세요")
        if type(offset) is not int or offset < 0:
            raise InvalidToolArguments("문자 위치는 0 이상의 정수여야 합니다")
        try:
            with self._folder() as fd, _open_read(fd, subagent_id + ".txt", None) as raw:
                info = os.fstat(raw)
                if info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise ValueError
                with open(raw, encoding="utf-8", newline="", closefd=False) as stream:
                    text = stream.read()
            if not safe_text(text):
                raise ValueError
        except (ValueError, OSError):
            raise InvalidToolArguments("보관된 보고서 원문을 안전하게 읽을 수 없습니다") from None
        if offset >= len(text):
            raise InvalidToolArguments("보고서의 문자 위치 범위를 벗어났습니다")
        return _encode({"offset": offset, "text": text[offset : offset + self.page_chars], "total": len(text)})

    def _room(self, history: History, request: ToolCall, result: ToolResult, empty: str) -> int:
        # 다음 호출의 지침·도구·요청 ID·결과 메타데이터와 직전 API 실측을 포함한다.
        base = self.engine.measure(history)
        fixed = self.engine.measure(history + (request, replace(result, content=empty)))
        observer = current_turn.get()
        if observer and observer.last_usage:
            fixed += max(0, observer.last_usage[0] - base)
        return max(0, self.engine.limits.budget - fixed)

    def _store(self, entry: dict, text: str) -> bool:
        identifier = "sa-" + entry["run_id"] if entry.get("resumed") else entry["subagent_id"]
        try:
            self._save(identifier, text)
        except (ValueError, OSError):
            _trace("저장 실패", len(text), 0, identifier)
            entry.update(
                status="failed", exit_reason="report_storage_failed",
                notice="긴 보고서를 저장할 수 없습니다. 이미 반영된 파일 변경을 직접 확인하세요.",
            )
            return False
        self._issued.add(identifier)
        allowed = self.engine.registry.gate.policy.tools.get("read_delegation_result") != "deny"
        entry["report"] = {
            "id": identifier, "total": len(text), "offset": len(text), "omitted": len(text),
            "tool": "read_delegation_result" if allowed else None,
        }
        return True

    def fit(self, history: History, request: ToolCall, result: ToolResult) -> ToolResult:
        payload = json.loads(result.content)
        if "results" not in payload:  # 백그라운드 접수증과 목록에는 보고서가 없다.
            return result
        failed = self._fit_entries(payload, lambda empty: self._room(history, request, result, empty))
        error = ToolErrorType.SUBAGENT_FAILED if failed else None
        return replace(result, content=_encode(payload), error_type=error)

    def notice(self, delegation_id, payload, user_controls=()):
        controls = ""
        if user_controls:
            changes = [
                f'{item["subagent_id"]} · ' + ("작업 중단" if item["action"] == "stop" else item["message"])
                for item in user_controls
            ]
            controls = ("[사용자가 /agents로 직접 변경한 최신 작업 지시]\n" + "\n".join(changes)
                        + "\n위 변경 사항이 이전 요청보다 우선한다. 이미 자식에게 보낸 지시다. "
                        "지금은 위임 결과에서 변경된 목표에 해당하는 값과 근거를 그대로 보고하라. "
                        "중단한 작업은 다시 실행하지 말고 미전달된 지시는 구분하라.")

        def room_for(empty):
            notice = DelegationNotice(empty, delegation_id, controls)
            cost = self.engine.measure(self.engine.session.context() + (notice,))
            return max(0, self.engine.limits.budget - cost)

        if payload["results"]:
            self._fit_entries(payload, room_for)
        return DelegationNotice(_encode(payload), delegation_id, controls)

    def _fit_entries(self, payload, room_for):
        entries = payload["results"]
        texts = [entry["summary"] for entry in entries]
        for entry in entries:
            entry["summary"] = ""
        cap = self.settings.max_summary_chars
        # 짧은 결과부터 실제 사용량만 차감한다. 새 참조와 조회 명세가 생길 때마다
        # 고정 비용을 다시 잰다. 한 번 보관한 원문은 다시 쓰지 않는다.
        while True:
            failed = sum(entry["status"] != "completed" for entry in entries)
            if len(entries) > 1:
                payload["status"] = ("failed" if failed == len(entries) else
                                     "partial_failure" if failed else "completed")
            room = int(room_for(_encode(payload)) * self.settings.summary_headroom_fraction)
            costs = [_cost(text) for text in texts]
            order = sorted(range(len(entries)), key=costs.__getitem__)
            pieces = [""] * len(entries)
            for left, i in zip(range(len(entries), 0, -1), order):
                entry, text, share = entries[i], texts[i], room // left
                if not text:
                    continue
                if "report" not in entry and (not cap or len(text) <= cap) and costs[i] <= share:
                    pieces[i] = text
                elif "report" not in entry:
                    if not self._store(entry, text):
                        texts[i] = ""
                    break
                else:
                    upper = min(len(text), cap or len(text)) - 1
                    n = _largest_fit(upper, lambda n: _cost(_excerpt(text, n)) <= share)
                    pieces[i] = _excerpt(text, n) if _cost("…") <= share else ""
                    entry["report"].update(offset=n - n // 4, omitted=len(text) - n)
                room -= _cost(pieces[i])
            else:
                break

        for entry, piece in zip(entries, pieces):
            entry["summary"] = piece
            if info := entry.get("report"):
                _trace("원문 보관", info["total"], info["total"] - info["omitted"], entry["subagent_id"])
        if len(entries) > 1 and (observer := current_turn.get()):
            observer.tool_event("SubagentBatchFinished", total=len(entries), completed=len(entries) - failed,
                                failed=failed, status=payload["status"])
        return failed

    def fit_page(self, history: History, request: ToolCall, result: ToolResult) -> ToolResult:
        page = json.loads(result.content)
        text, start, total = page.pop("text"), page["offset"], page["total"]
        empty = _encode(page | {"text": "", "next_offset": total})
        room = int(self._room(history, request, result, empty) * self.settings.summary_headroom_fraction)

        def render(n):
            return _encode(page | {"text": text[:n], "next_offset": start + n if start + n < total else None})

        n = _largest_fit(len(text), lambda count: _output_size(render(count)) - _output_size(empty) <= room)
        if not n:
            return ToolResult(result.call_id, "조회할 문맥 여유가 부족합니다.", ToolErrorType.INVALID_ARGUMENTS)
        _trace("원문 조회", total, n, request.arguments["subagent_id"])
        return replace(result, content=render(n))
