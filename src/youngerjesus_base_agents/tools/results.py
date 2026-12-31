"""세션별 원문 저장과 모델에 전달할 도구 결과의 크기를 관리한다."""

from dataclasses import dataclass, replace
import json
import sqlite3
from uuid import uuid4

from ..agent.messages import ToolCall, ToolErrorType, ToolResult, TurnError
from ..agent.turn_observer_lifecycle import current_turn
from ..approval.detection.secrets import safe_text
from .registry import InvalidToolArguments

BULK = {"web_extract", "web_search", "execute_code", "read_file", "search_files", "terminal", "process", "process_manage"}
SCHEMA = """CREATE TABLE IF NOT EXISTS tool_outputs (
    owner TEXT NOT NULL, id TEXT NOT NULL, tool TEXT NOT NULL, content TEXT NOT NULL,
    PRIMARY KEY(owner,id)
)"""


def _json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class BudgetConfig:
    fraction: float
    max_chars: int
    preview_chars: int
    per_tool: dict[str, int]
    overflow_retries: int
    max_lines: int = 2000
    max_line_length: int = 2000
    stdout_bytes: int = 50000
    stderr_bytes: int = 10000

    def __post_init__(self):
        if (type(self.fraction) not in (int, float) or not 0 < self.fraction <= 1
                or not isinstance(self.per_tool, dict) or not self.per_tool.keys() <= BULK
                or any(type(n) is not int or n < 1 for n in
                       (self.max_lines, self.max_line_length, self.stdout_bytes, self.stderr_bytes,
                        self.max_chars, self.preview_chars, self.overflow_retries, *self.per_tool.values()))):
            raise ValueError("tool_budget의 비율, 문자 수, 도구 이름과 복구 횟수를 확인하세요")


def _prefix(length, fits):
    lo, hi = 0, length
    while lo < hi:
        n = (lo + hi + 1) // 2
        if fits(n):
            lo = n
        else:
            hi = n - 1
    return lo


class ResultBudget:
    def __init__(self, engine, settings: BudgetConfig, page_chars: int):
        self.engine = engine
        self.config = settings
        self.page_chars = page_chars
        self._owner = None
        self._available = False
        registry = engine.registry
        registry.result_budget = self
        if engine.session:
            engine.session.store.db.execute(SCHEMA)
        registry.register_builtin(
            "read_tool_result", "이번 세션에 보관된 결과 원문을 읽는다. offset은 0부터 세는 문자 위치다. "
            "pattern이 있으면 그 위치부터 해당 문자열을 포함한 첫 줄로 이동한다. 계속 읽을 때 next_offset을 사용한다.",
            {"result_id": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
             "pattern": {"type": ["string", "null"]}}, self.read)

    @property
    def storage(self):
        chat = self.engine.session
        if chat:
            return chat.store.db, chat.session_id
        child = self.engine.lifecycle
        return child.db, child.session_id

    @property
    def available(self):
        db, owner = self.storage
        if self._owner != owner:
            self._available = bool(db.execute("SELECT 1 FROM tool_outputs WHERE owner=? LIMIT 1", (owner,)).fetchone())
            self._owner = owner
        return self._available

    def read(self, result_id, offset, pattern=None):
        db, owner = self.storage
        row = db.execute("SELECT tool,content FROM tool_outputs WHERE owner=? AND id=?", (owner, result_id)).fetchone()
        registry = self.engine.registry
        if not row or row[0] not in {t["name"] for t in registry.definitions}:
            raise InvalidToolArguments("현재 세션에서 허용된 원문 참조가 아닙니다")
        name, text = row
        if registry.gate and registry.gate.policy.rule(name) != "allow":
            raise InvalidToolArguments("원래 도구가 승인 대상이거나 차단되어 있습니다. 다시 요청하세요")
        if type(offset) is not int or not 0 <= offset < len(text):
            raise InvalidToolArguments("원문 문자 위치가 범위를 벗어났습니다")
        if pattern:
            match = text.find(pattern, offset)
            if match < 0:
                return _json(dict(found=False, next_offset=None))
            offset = max(offset, text.rfind("\n", 0, match) + 1)
        limit = min(self.page_chars, self.config.per_tool.get(name, self.config.max_chars))

        def page(n):
            end = offset + n
            return _json(dict(offset=offset, text=text[offset:end], next_offset=end if end < len(text) else None))

        def capacity():
            return _prefix(min(limit, len(text) - offset), lambda n: self.engine.limits.estimate(_json(page(n))) <= self.tokens)

        count = capacity()
        if pattern and match + len(pattern) > offset + count:
            # 긴 단일 행에서도 일치한 부분이 페이지 앞쪽에 오게 한다.
            offset = match
            count = capacity()
        if not count:
            raise InvalidToolArguments("원문을 표시할 예산이 부족합니다")
        if obs := current_turn.get():
            obs.tool_event("ToolResultRead", sent=count, total=len(text))
        return page(count)

    @property
    def tokens(self):
        return int(self.engine.limits.budget * self.config.fraction)

    @staticmethod
    def _insert(db, owner, ref, tool, content):
        db.execute("INSERT INTO tool_outputs VALUES (?,?,?,?)", (owner, ref, tool, content))

    def _save(self, tool, content):
        db, owner = self.storage
        if not self.engine.session and not safe_text(content):
            raise TurnError("민감한 자식 도구 결과는 원문으로 보관할 수 없습니다")
        ref = uuid4().hex
        try:
            # 같은 과거 턴을 다시 축소해도 원문을 중복 저장하지 않는다.
            prior = db.execute("SELECT id FROM tool_outputs WHERE owner=? AND tool=? AND content=? LIMIT 1",
                               (owner, tool, content)).fetchone()
            if prior:
                return prior[0]
            with db:
                self._insert(db, owner, ref, tool, content)
        except sqlite3.Error as exc:
            raise TurnError("도구 원문 보관 실패 — 결과를 생략해 계속할 수 없습니다") from exc
        self._owner, self._available = owner, True
        return ref

    def fit(self, call: ToolCall, result: ToolResult, *, emergency=False, batch_size=1):
        if (call.name not in BULK or result.archive_id
                or not (result.success or result.error_type == ToolErrorType.CODE_FAILED)):
            return result
        if call.name == "web_extract":
            from .web_tools_truncate import fit_extract
            return fit_extract(self, result, batch_size, emergency)
        # 묶음의 대용량 결과끼리 기존 결과 예산을 나눈다. 단독 호출의 상한은 그대로다.
        tokens = self.tokens // batch_size
        cfg = self.config
        text = result.content
        cap = cfg.per_tool.get(call.name, cfg.max_chars)
        if call.name == "execute_code" and not emergency:
            data = json.loads(text)
            clipped = {}
            for key, limit in (("output", cfg.stdout_bytes), ("error", cfg.stderr_bytes)):
                raw = data.get(key, "").encode()
                if len(raw) > limit:
                    clipped[key] = raw[:limit].decode(errors="ignore")
            if clipped:
                short = data | clipped | {"notice": "일부만 표시. read_tool_result로 원문 조회"}
                if self.engine.limits.estimate(_json(short)) + 64 <= tokens and len(_json(short)) + 64 <= cap:
                    ref = self._save(call.name, text)
                    return replace(result, content=_json(short | {"result_id": ref}), archive_id=ref)
        if call.name == "read_file" and any(call.arguments.get(k) for k in ("offset", "limit")):
            if any(len(line) > cfg.max_line_length for line in json.loads(text)["text"].splitlines()):
                cap = min(cap, cfg.max_line_length)
        if not emergency and len(text) <= cap and self.engine.limits.estimate(_json(text)) <= tokens:
            return result
        if call.name == "read_file" and self.engine.registry.files and not emergency:
            self.engine.registry.files.forget(call.arguments["path"])
        status = {}
        if call.name == "execute_code":
            payload = json.loads(text)
            status = {key: payload[key] for key in ("status", "kernel", "tool_calls_made")}
            status["failed_calls"] = len(payload["tool_errors"])
        if call.name in {"terminal", "process", "process_manage"}:
            payload = json.loads(text)
            status = {key: payload[key] for key in ("session_id", "status", "exit_code", "truncated") if key in payload}

        def preview(n, ref):
            head = n * 2 // 5
            return _json(dict(**status, result_id=ref, total_chars=len(text),
                              preview=text[:head] + "…" + text[len(text) - (n - head):],
                              notice="일부만 표시. read_tool_result로 원문을 검색하거나 이어 읽으세요."))

        size = min(cap, cfg.preview_chars, len(text) - 1)
        if emergency:
            size = 0
        n = _prefix(size, lambda k: self.engine.limits.estimate(_json(preview(k, "0" * 32))) <= tokens)
        if self.engine.limits.estimate(_json(preview(n, "0" * 32))) > tokens:
            raise TurnError("도구 원문 참조를 표시할 문맥 예산이 부족합니다")
        if emergency and self.engine.limits.estimate(_json(preview(n, "0" * 32))) >= self.engine.limits.estimate(_json(text)):
            return result
        ref = self._save(call.name, text)
        if obs := current_turn.get():
            emit = obs.emit if emergency else obs.tool_event
            emit("ToolResultStored", tool=call.name, total=len(text), sent=n, emergency=emergency)
        return replace(result, content=preview(n, ref), archive_id=ref)
