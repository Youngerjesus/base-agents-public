"""완료한 턴 스냅샷만 별도 스레드에서 요약한다. SQLite는 메인 스레드에서만 사용한다."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256

from .context_compressor_summary import summary_input, summary_instructions
from .context_compressor_window import middle_window, protected_tail, Checkpoint
from .messages import TurnError
from .turn_observer_lifecycle import TurnObserver, current_turn, observe_turn


def identity(chat, checkpoint, limits, model, payload):
    return (chat.session_id, checkpoint.head, checkpoint.through,
            tuple(chat.completed_ids()[:checkpoint.through]), limits, model.provider, model.model,
            model.reasoning_effort, sha256(payload.encode()).digest())


def _prepare(compressor, limits, model, session_id, payload, stream, profile=None):
    observer = TurnObserver(stream)
    observer.emit("TurnStarted", model=model.model, provider=model.provider, purpose="prepared",
                  session_id=session_id, max_model_calls=1)
    with observe_turn(observer):
        try:
            from contextlib import nullcontext
            from .transcript import Transcript
            log = Transcript(profile, session_id) if profile else None
            with log.run(observer.turn_id, purpose="prepared") if log else nullcontext():
                result = compressor.summarize_window(payload, limits, 1)
        except Exception:
            observer.reason = "compression_failed"
            observer.emit("PreparedFailed")
            observer.finish(False)
            raise TurnError("사전 요약 실패 — 기존 문맥을 유지합니다") from None
        observer.reason = "compressed"
        observer.emit("PreparedReady")
        observer.finish(None)
        return result


class PreparedCompaction:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prepare-summary")
        self.future = self.key = None

    def discard(self):
        if self.future:
            self.future.cancel()
        self.future = self.key = None

    def close(self):
        self.discard()
        self.executor.shutdown(wait=True, cancel_futures=True)

    def take(self, chat, checkpoint, limits, compressor, middle, previous):
        if not self.future:
            return None
        model = compressor.summarize.__self__
        key = identity(chat, checkpoint, limits, model, summary_input(previous, middle))
        observer = current_turn.get()
        if key != self.key:
            self.discard()
            if observer:
                observer.emit("PreparedDiscarded")
            return None
        future = self.future
        self.future = self.key = None
        result = future.result()
        if observer:
            observer.emit("PreparedUsed", through=checkpoint.through)
        return result

    def start(self, engine, model, budget, stream):
        chat, limits, cfg = engine.session, engine.limits, engine.compressor.settings
        if (not cfg.prepare_ahead or cfg.micro_compact or cfg.checkpoint_required or engine.memory_provider
                or not chat.last_usage or chat.last_usage[0] < cfg.trigger(limits) * (1-cfg.prepare_band)
                or engine.budgets.active != f"{model.provider}/{model.model}"):
            return False
        turns, old = chat.context_turns(), chat.checkpoint
        head = old.head if old else cfg.head_turns
        tail = protected_tail(turns, old, head, cfg, limits, engine.measure, ())
        middle = middle_window(turns, old, head, tail)
        if not middle:
            return False
        checkpoint = chat.with_anchors(Checkpoint(head, len(turns)-tail, cfg.prune_min_chars, "x"))
        if engine.measure(checkpoint.project(turns, cfg)) >= engine.measure(chat.context()):
            return False
        payload = summary_input(old.summary if old else "", middle)
        maximum = limits.window - min(limits.output_reserve, cfg.summary_tokens)
        cost = limits.estimate(summary_instructions(payload)) + limits.estimate(payload)
        if cost > min(maximum, cfg.chunk_input_tokens or maximum):
            return False
        key = identity(chat, checkpoint, limits, model, payload)
        if self.future and (not self.future.done() or self.key == key):
            return False
        registry = replace(model.registry, run_budget=budget)
        worker = replace(model, registry=registry, preview=None)
        compressor = replace(engine.compressor, summarize=worker.summarize)
        self.future = self.executor.submit(_prepare, compressor, limits, worker, chat.session_id, payload, stream,
                                           getattr(chat.store, "profile", None))
        self.key = key
        return True
