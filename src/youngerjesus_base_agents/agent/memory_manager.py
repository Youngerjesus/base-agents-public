"""압축 전 기억 제공자에게 보내는 사본, 버전과 실패 정책을 관리한다."""

from copy import deepcopy
from dataclasses import dataclass
from inspect import Parameter, signature
import json

from ..approval.detection.secrets import safe_text
from .context_compressor_summary import message_row
from .memory_provider import MemoryProvider, PRE_COMPRESS_CHECKPOINT_API_VERSION
from .messages import Answer, DelegationNotice, History, Question, ToolCall, TurnError
from .turn_observer_lifecycle import current_turn


def _safe(text: str) -> str:
    return text if safe_text(text) else "[비밀 포함 · 가림]"


def _provider_messages(history: History, *, direct_only: bool) -> list[dict]:
    rows = []
    for item in history:
        if isinstance(item, ToolCall):
            rows.extend({"role": "assistant", "content": _safe(text)} for text in item.spoken_text())
        if direct_only and (isinstance(item, DelegationNotice) or not isinstance(item, (Question, Answer))):
            continue
        row = message_row(item)
        if "content" in row:
            row["content"] = _safe(row["content"])
        if "arguments" in row:
            args = row["arguments"]
            row["arguments"] = deepcopy(args) if safe_text(json.dumps(args, ensure_ascii=False)) else {}
            row["tool"] = _safe(row["tool"])
        if hasattr(item, "call_id"):
            row["call_id"] = _safe(item.call_id)
        rows.append(row)
    return rows


def _event(stage: str, status: str, **details) -> None:
    if observer := current_turn.get():
        observer.emit("CompressionMemory", stage=stage, status=status, **details)


@dataclass(frozen=True)
class MemoryManager:
    provider: MemoryProvider | None = None

    def on_pre_compress(self, history: History, *, require_checkpoint: bool) -> str:
        provider = self.provider
        if provider is None:
            if not require_checkpoint:
                return ""
            _event("prepare", "missing")
            raise TurnError("필수 기억 체크포인트를 저장할 제공자가 없습니다. 기존 문맥을 유지합니다.")
        try:
            version = provider.pre_compress_checkpoint_api_version
        except Exception:
            _event("prepare", "failed")
            if require_checkpoint:
                raise TurnError("필수 기억 체크포인트 지원 여부를 확인하지 못했습니다. 기존 문맥을 유지합니다.") from None
            return ""
        capable = type(version) is int and version >= PRE_COMPRESS_CHECKPOINT_API_VERSION
        if require_checkpoint and not capable:
            _event("prepare", "unsupported")
            raise TurnError("제공자가 필수 기억 체크포인트 v2를 지원하지 않습니다. 기존 문맥을 유지합니다.")
        try:
            rows = _provider_messages(history, direct_only=capable)
            count = len(rows)
            kwargs = {}
            if capable:
                params = signature(provider.on_pre_compress).parameters
                if "require_checkpoint" in params or any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
                    kwargs["require_checkpoint"] = require_checkpoint
            context = provider.on_pre_compress(rows, **kwargs)
            if not isinstance(context, str):
                raise TypeError
            context = context.strip()
        except Exception:
            _event("prepare", "failed")
            if require_checkpoint:
                raise TurnError("필수 기억 체크포인트 저장 실패. 기존 문맥을 유지합니다.") from None
            return ""
        if not safe_text(context):
            context = ""
            _event("context", "redacted")
        _event("prepare", "saved" if capable else "notified", count=count, has_context=bool(context))
        return context

    def on_session_end(self, history: History) -> None:
        if self.provider is not None:
            try:
                self.provider.on_session_end(_provider_messages(history, direct_only=False))
            except Exception:
                _event("boundary", "failed")
            else:
                _event("boundary", "notified")
