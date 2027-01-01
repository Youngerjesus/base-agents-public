"""현재 세션의 문맥 조회와 매 모델 호출 전 예산 검사를 연결한다."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
import json

from ..tools.registry import ToolRegistry
from .context_breakdown import ContextLimits, breakdown, estimate
from .context_compressor import CompressionSkipped, ContextCompressor
from .context_compressor_sampling import SummaryBudget, summarize_chunks
from .memory_manager import MemoryManager
from .memory_provider import MemoryProvider
from .messages import History, TurnError
from .model_metadata import ModelBudgets
from .turn_overflow import exceeded, trim_outputs
from .session_persistence import Conversation
from .turn_observer_lifecycle import current_turn


@dataclass
class ContextEngine:
    limits: ContextLimits
    registry: ToolRegistry | None
    session: Conversation | None
    compressor: ContextCompressor | None = None
    memory_provider: Callable[[str], MemoryProvider] | None = None

    budgets: ModelBudgets | None = None
    prepared: object = None
    cache: object = None
    active_summary: tuple[str, str] = ("", "")

    def counts(self, history):
        counts = breakdown(history, self.registry, self.limits.estimate)
        if self.budgets and self.budgets.margin:
            counts["실측 보정"] = self.budgets.margin
        return counts

    def compress(self, pending: History = (), *, number: int | SummaryBudget = 1, before: int | None = None, micro=False):
        assert self.session and self.compressor
        if before is None:
            before = self.measure(self.session.context() + pending)
        candidate = self
        prompt_payload = None
        if self.registry and self.registry.memory_store and self.registry.prompt:
            # 압축 후 실제로 전송할 사본으로 비용을 재고 채택 전까지 원본은 그대로 둔다.
            try:
                snapshot = self.registry.memory_store.load_from_disk()
            except (OSError, ValueError) as error:
                raise TurnError("압축할 프로필 기억을 읽지 못했습니다") from error
            prompt = replace(self.registry.prompt, memory=snapshot)
            candidate = replace(self, registry=replace(self.registry, prompt=prompt))
            prompt_payload = json.dumps(asdict(prompt), ensure_ascii=False)
        provider = self.memory_provider(self.session.session_id) if self.memory_provider else None
        try:
            result = self.compressor.compress(self.session, self.limits, candidate.measure, pending, number=number,
                                              before=before, prompt_payload=prompt_payload,
                                              memory=MemoryManager(provider), prepared=self.prepared, micro=micro)
        except TurnError:
            if observer := current_turn.get():
                observer.emit("ContextRecoveryFailed", stage="compression",
                              checkpoint=bool(self.session.checkpoint))
            raise
        if isinstance(result, tuple) and candidate is not self:
            self.registry.prompt = candidate.registry.prompt
        return result

    def compact_pending(self, history, size, number):
        from .context_compressor_window import split_pending, active_summary

        offset = len(self.session.context())
        parts = split_pending(history[offset:])
        if not parts:
            return None
        previous, keep, middle, recent = parts
        prefix = history[:offset] + keep
        marker = active_summary("x", history[offset:-len(recent)])
        if self.measure(prefix + (marker,) + recent) >= min(size, self.limits.budget):
            return None
        cfg = self.compressor.settings
        memory = MemoryManager(self.memory_provider(self.session.session_id) if self.memory_provider else None)
        hints = memory.on_pre_compress(history, require_checkpoint=cfg.checkpoint_required)
        text = summarize_chunks(self.compressor, keep + middle, previous, hints, self.limits, number, active_turn=True)
        result = prefix + (replace(marker, text=text),) + recent
        after = self.measure(result)
        if after >= size or after > self.limits.budget:
            raise TurnError("진행 중인 턴의 요약이 줄지 않았거나 입력 한도를 초과했습니다")
        memory.on_session_end(history)
        from .transcript import record
        record("ActiveSummary", summary=text, keep_from=recent[0].call_id)
        self.active_summary = text, recent[0].call_id
        if obs := current_turn.get():
            obs.emit("ContextCompressed", before=size, after=after, pairs=len(middle)//2, active=True)
        return result

    def auto_compress(self, history: History, size: int, number: int, *, force=False) -> History | None:
        session, compressor = self.session, self.compressor
        if not session or not compressor or (not force and size < compressor.settings.trigger(self.limits)):
            return None
        pending = history[len(session.context()):]
        try:
            if candidate := self.compact_pending(history, size, number):
                return candidate
            result = self.compress(pending, number=number, before=size)
        except TurnError:
            if observer := current_turn.get():
                observer.reason = "compression_failed"
            raise
        if result is None or isinstance(result, CompressionSkipped):
            return None
        return session.context() + pending

    def measure(self, history: History) -> int:
        return sum(self.counts(history).values())

    def prune(self, history, *, notify=True):
        from .context_compressor_prune import prune_completed
        if not self.session or not self.compressor:
            return history
        completed = self.session.context()
        if not completed or history[:len(completed)] != completed:
            return history
        candidate, old, duplicates = prune_completed(history, completed, self.compressor.settings)
        if old or duplicates:
            before = self.measure(history)
            saved = before - self.measure(candidate)
            if saved > 0:
                from .turn_proactive_prune import retained_tokens
                at_risk = retained_tokens(self, history, candidate)
                pressure = before >= self.compressor.settings.trigger(self.limits)
                defer = not pressure and at_risk > saved
                if notify and (obs := current_turn.get()):
                    obs.emit("CachePruneDecision", saved=saved, affected=at_risk, pressure=pressure, deferred=defer)
                if defer:
                    return history
                if notify and (observer := current_turn.get()):
                    observer.emit("ContextPruned", old=old, duplicates=duplicates, saved=saved)
                return candidate
        return history

    def prepare(self, history: History, summary_number: int | SummaryBudget | None = None) -> tuple[History, int]:
        size = self.measure(history)
        if size <= self.limits.budget:
            history = self.prune(history)
            size = self.measure(history)
        else:
            # 초과한 원문은 먼저 보관해 재개 때도 동일한 read_tool_result ID를 돌려준다.
            history = trim_outputs(self, history)
            size = self.measure(history)
            if size <= self.limits.budget:
                # 이번 호출을 복구한 직후 이전 턴의 원문을 다시 불러와 요약하지 않는다.
                return history, 0
        if summary_number is not None:
            if isinstance(summary_number, int):
                summary_number = SummaryBudget(summary_number)
            compressed = self.auto_compress(history, size, summary_number)
            if compressed is not None:
                # compress()는 후보 전체를 재측정한 뒤에만 반영한다.
                return compressed, summary_number.used
        if size > self.limits.budget:
            raise exceeded(self, history)
        return history, 0

    def report(self) -> str:
        session = self.session
        assert session is not None
        counts = self.counts(self.prune(session.context(), notify=False))
        size = sum(counts.values())
        limit = self.limits
        lines = [
            f"문맥 · {session.store.scope.model} · 전체 {limit.window:,} · 출력 여유 {limit.output_reserve:,}",
            f"입력 추정 {size:,} / {limit.budget:,} 토큰 ({size / limit.budget:.1%})"
            f" · 남음 {max(0, limit.budget - size):,}",
            " · ".join(f"{key} {count:,}" for key, count in counts.items()),
        ]
        if self.budgets:
            lines.append(f"계산 모델 {self.budgets.active} · 토큰당 약 {limit.bytes_per_token}바이트 · 실측 보정 {self.budgets.margin:,}")
        if self.compressor:
            settings = self.compressor.settings
            lines.append(f"자동 압축 {settings.trigger(limit)/limit.budget:.1%} ({settings.trigger(limit):,}토큰) · 앞 {settings.head_turns}턴 · 최근 {settings.tail_turns}턴 보호")
            if settings.tail_mode == "lean":
                from .context_compressor_tail import lean_tail_budget
                lines.append(f"최근 문맥 lean · 목표 {lean_tail_budget(settings, limit):,} 토큰 · 최근 도구 {settings.tail_tool_rounds}묶음 보호")
            else:
                lines.append(f"최근 문맥 legacy · 최근 토큰 비율 {settings.tail_fraction:.0%}")
            provider = self.memory_provider(session.session_id) if self.memory_provider else None
            policy = "필수" if settings.checkpoint_required else "선택"
            count = provider.checkpoint_count() if provider else None
            stored = f" · 최근 사전 저장 {count}건" if count is not None else ""
            lines.append(f"기억 체크포인트 {policy} · 제공자 {provider.name if provider else '없음'}{stored}")
        if checkpoint := session.checkpoint:
            lines.append(f"압축한 완료 턴 {checkpoint.head + 1}~{checkpoint.through} · /search 검색어로 원문 확인")
        usage = session.last_usage
        if usage is None:
            lines.append("직전 API 실측 없음")
        else:
            inputs, outputs, cached = usage
            cache = f"{cached:,}" if cached is not None else "미상"
            if inputs and cached is not None:
                lines.append(f"직전 입력 캐시 비율 {cached/inputs:.1%} · 미적중 {inputs-cached:,}")
            lines.append(f"직전 API 실측 입력 {inputs:,} (캐시 포함 {cache}) · 출력 {outputs:,}")
        return "\n".join(lines)
