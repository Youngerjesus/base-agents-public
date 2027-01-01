"""압축 후보를 원문과 별도로 만들고, 줄어든 요청만 활성 문맥으로 채택한다."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

from .context_breakdown import ContextLimits
from .context_compressor_summary import summary_instructions
from .context_compressor_sampling import SummaryBudget, summarize_chunks
from .context_compressor_window import Checkpoint, middle_window, protected_tail
from .memory_manager import MemoryManager
from .messages import History, Summary, TurnError
from .session_persistence import Conversation
from .turn_observer_lifecycle import current_turn


@dataclass(frozen=True)
class CompressionSettings:
    threshold: float
    head_turns: int
    tail_turns: int
    prune_min_chars: int
    summary_tokens: int
    checkpoint_required: bool = False
    small_window: int = 512000
    small_floor: float = 0.75
    threshold_tokens: int = 0
    duplicate_min_chars: int = 512
    tail_fraction: float = 0.20
    prepare_ahead: bool = False
    prepare_band: float = 0.12
    micro_compact: bool = False
    micro_compact_every_n_turns: int = 1
    cache_seconds: int = 300
    anchor_chars: int = 7000
    chunk_input_tokens: int = 0
    tail_mode: str = "legacy"
    tail_window_share: float = .025
    tail_trigger_share: float = .50
    tail_floor: int = 10000
    tail_cap: int = 25000
    tail_min_chars: int = 1500
    tail_tool_rounds: int = 6

    def trigger(self, limits):
        ratio = max(self.threshold, self.small_floor) if limits.window < self.small_window else self.threshold
        return min(limits.budget, self.threshold_tokens or int(limits.budget * ratio))

    def __post_init__(self):
        if (type(self.threshold_tokens) is not int or self.threshold_tokens < 0
                or type(self.small_window) is not int or self.small_window < 0
                or type(self.small_floor) not in (float, int) or not 0 <= self.small_floor <= 1):
            raise ValueError("압축 시작 토큰과 작은 창 설정을 확인하세요")
        if (self.tail_mode not in ("legacy", "lean")
                or any(type(n) is not int or n < 1 for n in (
                    self.tail_floor, self.tail_cap, self.tail_min_chars, self.tail_tool_rounds))
                or self.tail_floor > self.tail_cap
                or any(type(x) not in (int, float) or not 0 < x <= 1
                       for x in (self.tail_window_share, self.tail_trigger_share))):
            raise ValueError("최근 문맥 크기와 보호 범위를 확인하세요")
        if (type(self.prepare_ahead) is not bool or type(self.micro_compact) is not bool
                or type(self.prepare_band) not in (float, int) or not 0 < self.prepare_band < 1
                or type(self.micro_compact_every_n_turns) is not int or self.micro_compact_every_n_turns < 1):
            raise ValueError("사전 요약 및 점진 압축 설정을 확인하세요")
        if type(self.cache_seconds) is not int or self.cache_seconds < 0:
            raise ValueError("compression.cache_seconds는 0 이상 정수여야 합니다")
        if type(self.anchor_chars) is not int or self.anchor_chars < 0:
            raise ValueError("compression.anchor_chars는 0 이상 정수여야 합니다")
        if type(self.chunk_input_tokens) is not int or self.chunk_input_tokens < 0:
            raise ValueError("compression.chunk_input_tokens는 0 이상 정수여야 합니다")
        if type(self.tail_fraction) not in (int, float) or not 0 <= self.tail_fraction < 1:
            raise ValueError("compression.tail_fraction은 0 이상 1 미만이어야 합니다")
        if type(self.checkpoint_required) is not bool:
            raise ValueError("compression.checkpoint_required는 true 또는 false로 지정하세요")
        if (type(self.threshold) not in (float, int) or not 0 < self.threshold <= 1
                or any(type(n) is not int or n < 1 for n in (
                    self.head_turns, self.tail_turns, self.prune_min_chars, self.duplicate_min_chars, self.summary_tokens))):
            raise ValueError("압축 비율은 0 초과 1 이하, 보호 턴과 크기는 양의 정수여야 합니다")


@dataclass(frozen=True)
class CompressionSkipped:
    before: int
    middle_tokens: int
    fixed_tokens: int
    minimum: int


@dataclass(frozen=True)
class ContextCompressor:
    settings: CompressionSettings
    summarize: Callable[[str, int], str]

    def compress(self, chat: Conversation, limits: ContextLimits, measure: Callable[[History], int],
                 pending: History = (), *, number: int | SummaryBudget = 1, before: int | None = None,
                 prompt_payload: str | None = None, prepared=None, micro=False,
                 memory: MemoryManager = MemoryManager()) -> tuple[int, int] | CompressionSkipped | None:
        turns = chat.context_turns()
        old, cfg = chat.checkpoint, self.settings
        head = old.head if old else cfg.head_turns
        if micro:
            from .micro_compaction import micro_tail
            tail = micro_tail(turns, old, cfg)
        else:
            tail = protected_tail(turns, old, head, cfg, limits, measure, pending)
        middle = middle_window(turns, old, head, tail)
        if not middle:
            return None

        if before is None:
            before = measure(chat.context() + pending)
        # 유효한 요약은 UTF-8 기준 최소 1바이트다. 실제 투영을 써서 앞 구간의
        # 도구 축소, 기존 요약 교체, 검색 지침과 진행 중인 턴까지 반영한다.
        shortest = Checkpoint(head, len(turns) - tail, cfg.prune_min_chars, "x")
        shortest = chat.with_anchors(shortest)
        minimum = measure(shortest.project(turns, cfg) + pending)
        observer = current_turn.get()
        if minimum >= before:
            base = measure(())
            skipped = CompressionSkipped(before, measure(middle) - base,
                                         measure((Summary(""),)) - base, minimum)
            if observer:
                observer.emit("ContextCompressionSkipped", **asdict(skipped))
            return skipped

        if observer:
            from .context_compressor_tail import lean_tail_budget
            observer.emit("CompressionWindow", mode=cfg.tail_mode,
                          target=lean_tail_budget(cfg, limits) if cfg.tail_mode == "lean" else None, head=head, tail=tail, through=shortest.through,
                          tail_tokens=measure(tuple(x for t in turns[-tail:] for x in t)) - measure(()))
        original = chat.context() + pending if memory.provider is not None else ()
        hints = memory.on_pre_compress(original, require_checkpoint=cfg.checkpoint_required)
        previous = old.summary if old else ""
        summary = None
        if prepared and not micro and memory.provider is None and not cfg.checkpoint_required:
            summary = prepared.take(chat, shortest, limits, self, middle, previous)
        if summary is None:
            summary = summarize_chunks(self, middle, previous, hints, limits, number)
        candidate = replace(shortest, summary=summary)
        after = measure(candidate.project(turns, cfg) + pending)
        if after >= before:
            raise TurnError("압축 후 입력이 줄지 않아 기존 문맥을 유지합니다")
        if after > limits.budget:
            raise TurnError("압축 후에도 문맥 한도 초과 — 기존 문맥을 유지합니다")
        memory.on_session_end(original)
        from .transcript import record
        record("Checkpoint", summary=summary, through=candidate.through)
        chat.adopt(candidate, prompt_payload)
        if observer:
            observer.emit("ContextCompressed", before=before, after=after, through=candidate.through)
        return before, after

    def summarize_window(self, payload: str, limits: ContextLimits, number: int) -> str:
        """부모의 완료 턴과 자식의 도구 쌍에 같은 요약 예산·관측 경계를 적용한다."""
        observer = current_turn.get()
        max_output = min(self.settings.summary_tokens, limits.output_reserve)
        if limits.estimate(summary_instructions(payload)) + limits.estimate(payload) > limits.window - max_output:
            raise TurnError("요약 입력이 문맥 한도를 초과했습니다. 기존 문맥을 유지합니다.")

        if observer:
            observer.start_model(number, summary=True)
        try:
            summary = self.summarize(payload, max_output)
            if not summary.strip():
                raise TurnError("빈 요약을 받았습니다")
        except (Exception, KeyboardInterrupt):
            if observer:
                observer.end_model(None)
            raise
        if observer:
            observer.end_model("summary")
        return summary
