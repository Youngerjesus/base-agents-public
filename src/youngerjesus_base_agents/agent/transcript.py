"""재생용 대화와 분리한 실행 기록. 제공자에게 보내거나 일반 추적에 합치지 않는다."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import stat
from types import SimpleNamespace
from uuid import uuid4

from ..approval.detection.secrets import safe_text
from ..paths import project_home
from .messages import TurnError


class TranscriptError(TurnError):
    def __init__(self):
        super().__init__("상세 실행 기록 저장 실패 · 실행을 중단합니다")


_active = ContextVar("active_transcript", default=None)
_MASK = "[REDACTED]"
_GOOGLE_KEY = re.compile(r"AIza[0-9A-Za-z_-]{35}")
_PRIVATE_KEY = re.compile(r"-----BEGIN [\w ]*PRIVATE KEY-----.*?(?:-----END [\w ]*PRIVATE KEY-----|\Z)", re.S)
_SECRET_FIELD = re.compile(r"(?:.*(?:api[_-]?key|secret|password|passwd|token)|authorization|cookie|x-api-key)", re.I)


def _clean(value):
    if isinstance(value, str):
        value = _GOOGLE_KEY.sub(_MASK, value)
        if safe_text(value):
            return value
        # 도구 인자처럼 JSON 안에 다시 인코딩한 문자열도 검사한다.
        if value.lstrip().startswith(("{", "[")):
            try:
                return json.dumps(_clean(json.loads(value)), ensure_ascii=False)
            except ValueError:
                pass
        value = _PRIVATE_KEY.sub(_MASK, value)
        return "\n".join(line if safe_text(line) else _MASK for line in value.split("\n"))
    if isinstance(value, dict):
        return {str(k) if safe_text(str(k)) else _MASK:
                _MASK if _SECRET_FIELD.fullmatch(str(k)) else _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, Path):
        return _clean(str(value))
    if hasattr(value, "model_dump"):
        return _clean(value.model_dump(mode="json", exclude_unset=True))
    if is_dataclass(value):
        return _clean(asdict(value))
    if isinstance(value, SimpleNamespace):
        return _clean(vars(value))
    return value


def _component(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("상세 기록 식별자가 잘못됐습니다")
    return name


def _append(path, row):
    if os.name != "posix":
        raise TranscriptError()
    try:
        payload = json.dumps(_clean(row), ensure_ascii=False, allow_nan=False) + "\n"
        # 쓰기 전에 각 하위 디렉터리와 최종 파일의 소유권·링크·공개 권한을 확인한다.
        folders = [path.parent, path.parent.parent]
        if path.name != "main.jsonl":
            folders.append(path.parent.parent.parent)
        for folder in reversed(folders):
            folder.mkdir(mode=0o700, exist_ok=True, parents=folder == folders[-1])
            info = folder.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise TranscriptError()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        with os.fdopen(fd, "ab", buffering=0) as file:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_nlink != 1 or info.st_mode & 0o077):
                raise TranscriptError()
            data = payload.encode()
            if file.write(data) != len(data):
                raise TranscriptError()
    except (OSError, TypeError, ValueError, RecursionError, OverflowError):
        raise TranscriptError() from None


@dataclass(frozen=True)
class Transcript:
    profile: Path
    session_id: str
    role: str = "main"
    agent_id: str = "main"
    parent_id: str | None = None

    @classmethod
    def for_project(cls, project_name: str, *, session_id: str | None = None):
        return cls(project_home(project_name), session_id or uuid4().hex)

    def child(self, role: str):
        return Transcript(self.profile, self.session_id, role, uuid4().hex, self.agent_id)

    @property
    def path(self):
        root = self.profile / "transcripts" / _component(self.session_id)
        if self.agent_id == "main":
            return root / "main.jsonl"
        return root / "subagents" / (_component(self.agent_id) + ".jsonl")

    def _write(self, run_id, event, fields):
        _append(self.path, dict(at=datetime.now(timezone.utc).isoformat(), session_id=self.session_id,
                                agent_id=self.agent_id, parent_id=self.parent_id, role=self.role,
                                run_id=run_id, event=event, data=fields))

    @contextmanager
    def run(self, run_id=None, **metadata):
        run_id = run_id or uuid4().hex
        parent = _active.get()
        if parent and parent[0].session_id == self.session_id and parent[0].agent_id == self.parent_id:
            metadata["parent_run_id"] = parent[1]
        self._write(run_id, "Started", metadata)
        token = _active.set((self, run_id))
        try:
            yield self
        except TranscriptError:
            raise
        except BaseException as error:
            details = {"error_type": type(error).__name__}
            if isinstance(error, TurnError):
                details["reason"] = str(error)
            self._write(run_id, "Interrupted" if isinstance(error, KeyboardInterrupt) else "Failed", details)
            raise
        else:
            self._write(run_id, "Completed", {})
        finally:
            _active.reset(token)

    def validation(self, draft, *, accepted: bool, reason: str):
        current = _active.get()
        if not current or current[0] is not self:
            raise ValueError("검증은 해당 에이전트의 transcript.run() 안에서 기록하세요")
        record("Validation", draft=draft, accepted=accepted, reason=reason)

    def call(self, body, send):
        """외부 모델의 JSON 본문과 결과만 기록한다. 인증은 send 내부에서 처리한다."""
        current = _active.get()
        if not current or current[0] is not self:
            raise ValueError("모델은 해당 에이전트의 transcript.run() 안에서 호출하세요")
        with exchange("custom", body):
            result = send(body)
            record("ModelResponse", body=result)
            return result


def main_run(chat, observer=None, purpose="answer"):
    profile = getattr(getattr(chat, "store", None), "profile", None)
    if profile:
        return Transcript(profile, chat.session_id).run(observer.turn_id if observer else None, purpose=purpose)
    return nullcontext()


def record(event, **fields):
    if current := _active.get():
        current[0]._write(current[1], event, fields)


def recorder(save):
    if not _active.get():
        return save

    def both(item):
        record(type(item).__name__, message=item)
        if save:
            save(item)
    return both


@contextmanager
def exchange(provider, body, **metadata):
    record("ModelRequest", provider=provider, body=body, **metadata)
    try:
        yield
    except TranscriptError:
        raise
    except BaseException as error:
        from openai import APIStatusError
        if isinstance(error, APIStatusError):
            try:
                body = error.response.json()
            except ValueError:
                body = error.response.text
            record("ModelResponse", status=error.status_code, body=body)
        record("ModelError", error_type=type(error).__name__, status=getattr(error, "status_code", None))
        raise


@contextmanager
def streamed(events):
    """조각별로 저장하면 분할된 비밀이 노출되므로 받은 구간을 모아서 검사한다."""
    if not _active.get():
        yield events
        return
    rows = []

    def capture():
        for event in events:
            rows.append(event.model_dump(mode="json", exclude_unset=True) if hasattr(event, "model_dump") else event)
            yield event

    try:
        yield capture()
    finally:
        fragments = {}

        def collect(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key in ("text", "delta", "thinking", "partial_json", "arguments") and isinstance(value, str):
                        fragments.setdefault(key, []).append(node)
                    else:
                        collect(value)
            elif isinstance(node, list):
                for part in node:
                    collect(part)

        snapshot = deepcopy(rows)
        collect(snapshot)
        for key, parts in fragments.items():
            joined = "".join(part[key] for part in parts)
            if not safe_text(joined) or _GOOGLE_KEY.search(joined):
                for part in parts:
                    part[key] = _MASK
        record("ModelStream", events=snapshot)


def auxiliary(cli, purpose, **body):
    with main_run(getattr(cli, "conversation", None), purpose=purpose), exchange("openai", body):
        result = cli.agent.model.client.responses.create(**body)
        record("ModelResponse", body=result)
        return result


def invoke(model, history):
    # 사용자 정의 Python 모델은 내부 HTTP 본문 대신 실제 함수 입력과 반환값을 관측한다.
    if not _active.get():
        return model(history)
    from .turn_api_call import ResponsesModel
    if isinstance(model, ResponsesModel):
        return model(history)
    with exchange("python", history, model=getattr(model, "__name__", type(model).__name__)):
        result = model(history)
        record("ModelResponse", body=result)
        return result
