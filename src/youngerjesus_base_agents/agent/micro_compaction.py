"""대화가 끝날 때 가장 오래된 미압축 턴 하나만 요약한다."""

from .context_compressor_sampling import SummaryBudget
from .messages import TurnError
from .turn_observer_lifecycle import TurnObserver, observe_turn


def micro_tail(turns, previous, settings):
    start = previous.through if previous else settings.head_turns
    return max(settings.tail_turns, len(turns) - start - 1)


def after_turn(cli, budget):
    engine, chat = cli.agent.context, cli.conversation
    cfg, registry = engine.compressor.settings, engine.registry
    if (not budget or budget.sent >= budget.limit or cfg.checkpoint_required
            or (registry.background and registry.background.jobs)):
        return
    if not cfg.micro_compact:
        if engine.prepared and engine.prepared.start(engine, cli.agent.model, budget, cli.stream):
            if cli.show_trace:
                cli.emit("trace", "[PreparedStarted] 다음 압축을 위한 사전 요약 시작")
        return
    count = len(chat.completed_ids())
    start = chat.checkpoint.through if chat.checkpoint else cfg.head_turns
    if count <= start + cfg.tail_turns or count % cfg.micro_compact_every_n_turns:
        return
    observer = TurnObserver(cli.stream, cli.event)
    observer.emit("TurnStarted", model=cli.model, purpose="micro", session_id=chat.session_id, max_model_calls=1)
    previous = registry.run_budget
    registry.run_budget = budget
    with observe_turn(observer):
        try:
            from .transcript import main_run
            with main_run(chat, observer, "micro"):
                result = engine.compress(number=SummaryBudget(1, 1), micro=True)
            observer.reason = "compressed" if isinstance(result, tuple) else "compression_skipped"
        except TurnError:
            observer.reason = "compression_failed"
            raise
        finally:
            registry.run_budget = previous
            metrics = observer.finish(None)
            if cli.show_trace:
                cli.emit("meta", f'점진 압축 · 모델 {metrics["model_calls"]}회 · {metrics["termination_reason"]}')
