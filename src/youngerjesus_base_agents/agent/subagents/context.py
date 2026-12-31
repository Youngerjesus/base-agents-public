"""자식 한 턴에서 최초 지시와 최근 도구 쌍을 유지하며 나머지를 묶는다."""

from dataclasses import dataclass

from ..context_compressor_sampling import summarize_chunks
from ..context_engine import ContextEngine
from ..memory_manager import MemoryManager
from ..memory_provider import MemoryProvider
from ..messages import ChildSummary, History, Question, ToolCall, ToolResult, TurnError
from .resumable import ChildSession
from ..turn_observer_lifecycle import current_turn
from .config import DelegationSettings


def _tool_facts(pairs, preserved):
    for call, result in zip(pairs, pairs[1:]):
        if not isinstance(call, ToolCall) or not isinstance(result, ToolResult):
            continue
        row = {"tool": call.name, "status": result.error_type or "ok", "preserved": preserved}
        if (call.name == "read_file" and result.success and not result.archive_id
                and call.arguments.get("offset") is None and call.arguments.get("limit") is None):
            row["full_file"] = call.arguments["path"]
        yield row


@dataclass(kw_only=True)
class ChildContext(ContextEngine):
    settings: DelegationSettings
    checkpoint: MemoryProvider | None = None
    lifecycle: ChildSession | None = None

    _staging: bool = False

    def prepare(self, history, summary_number=None):
        control = self.registry.child_control
        if not control:
            return super().prepare(history, summary_number)
        control.check()
        history, used = super().prepare(history, summary_number)
        # 압축 중 들어온 지시도 다음 요청에 싣는다. 도구 결과 뒤에만 새 user 행을 추가한다.
        steer = control.pending() if isinstance(history[-1], ToolResult) else None
        if not steer:
            control.check()
            return history, used
        self.registry.loop_notice = ""
        self._staging = True
        try:
            history, extra = super().prepare(history + (steer,), None if used else summary_number)
        finally:
            self._staging = False
        # 모델 요청에 넣기로 확정한 경계다. 이후의 중단은 진행 중인 요청으로 정산한다.
        control.deliver(steer, self.lifecycle.record)
        return history, used + extra

    def auto_compress(self, history: History, size: int, number: int, *, force=False) -> History | None:
        cfg = self.compressor.settings
        threshold = cfg.trigger(self.limits)
        cap = self.settings.compression_threshold_tokens
        if not force and size < min(threshold, cap or threshold):
            return None
        previous = history[1] if len(history) > 1 and isinstance(history[1], ChildSummary) else None
        start = 2 if previous else 1
        # 후속 지시와 최근 도구 쌍은 통째로 유지한다. 재개 전 답변·질문도 중간 구간에 섞인다.
        calls = [i for i, item in enumerate(history) if isinstance(item, ToolCall) and not item.batch_index]
        cut = calls[-self.settings.keep_recent_pairs] if len(calls) >= self.settings.keep_recent_pairs else start
        latest = max(i for i, item in enumerate(history) if isinstance(item, Question))
        if latest:
            cut = min(cut, latest)
        if cut <= start:
            return None
        brief, middle, recent = history[:1], history[start:cut], history[cut:]
        # 요약기는 보호 구간의 본문을 보지 못하므로, 실행이 끝난 사실과 순서는 하네스가 전달한다.
        facts = list(_tool_facts(middle, False))
        reads = (previous.reads if previous else ()) + tuple(f["full_file"] for f in facts if "full_file" in f)
        if self.measure(brief + (ChildSummary("x", reads),) + recent) >= min(size, self.limits.budget):
            return None
        observer = current_turn.get()
        memory = MemoryManager(self.checkpoint)
        try:
            hints = memory.on_pre_compress(history, require_checkpoint=cfg.checkpoint_required)
            text = summarize_chunks(
                self.compressor, brief + middle, previous.text if previous else "", hints,
                self.limits, number, control=self.registry.child_control,
                child_tools={
                    "previous_full_reads": previous.reads if previous else (),
                    "new_calls": facts + list(_tool_facts(recent, True)),
                },
            )
            candidate = brief + (ChildSummary(text, reads),) + recent
            after = self.measure(candidate)
            if after >= size or after > self.limits.budget:
                raise TurnError("자식 압축 결과가 줄지 않았거나 입력 예산을 초과했습니다")
        except TurnError:
            if observer:
                observer.reason = "compression_failed"
            raise
        if self.lifecycle:
            # 요약 당시 DB에 없는 지시는 실제 전달 시 별도로 저장한다.
            self.lifecycle.compressed(candidate[1], len(recent) - int(self._staging))
        memory.on_session_end(history)
        if observer:
            observer.emit("ContextCompressed", before=size, after=after, pairs=len(facts))
        return candidate
