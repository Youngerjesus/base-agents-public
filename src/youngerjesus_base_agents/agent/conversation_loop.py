"""모델 응답에 따라 답변을 확정하거나 도구 결과로 다음 호출을 준비한다."""

from collections.abc import Callable

from ..tools.registry import ToolRegistry
from .context_engine import ContextEngine
from . import transcript
from .context_compressor_sampling import SummaryBudget
from . import retry_utils
from .credential_auth_recovery import AuthenticationFailed, Credentials
from .turn_tool_validation import BrokenCall
from .turn_empty_response import EmptyResponse, RetryHint
from .turn_truncation import Continuation, OutputLimit
from .messages import Answer, DelegationNotice, History, Model, Question, Recorder, TurnError
from .turn_observer_lifecycle import current_turn
from .skill_commands import prepare_turn
from .tool_guardrails import ProgressGuard, ToolGuardrails
from .turn_tool_round import run_tool_batch
from .turn_overflow import ProviderOverflow, exceeded, trim_outputs


def run_conversation(
    question: str | DelegationNotice,
    model: Model,
    *,
    max_model_calls: int,
    trace: Callable[[str], None] = print,
    registry: ToolRegistry | None = None,
    conversation_history: History = (),
    record: Recorder | None = None,
    max_identical_failures: int | None = None,
    context: ContextEngine | None = None,
) -> str:
    if type(max_model_calls) is not int or max_model_calls < 1:
        raise ValueError("max_model_calls는 양의 정수여야 합니다.")

    from .iteration_budget import RunSettings, Iterations, UNLIMITED
    guardrails = None
    budget = registry.run_budget if registry else None
    iterations = Iterations(registry.run_settings or RunSettings()) if registry else Iterations(RunSettings())
    if registry:
        guardrails = (ToolGuardrails.from_config() if max_identical_failures is None
                      else ToolGuardrails(max_identical_failures))
        registry.loop_notice = ""
        if registry.loop_settings:
            guardrails.progress = ProgressGuard(**registry.loop_settings)
        if registry.memory_store:
            registry.memory_store.failures = 0
        registry.delegated_calls = 0
        if registry.resumable_child and registry.iterations:
            iterations = registry.iterations
        registry.iterations = iterations
        prepare_turn(registry)
    record = transcript.recorder(record)
    user = question if isinstance(question, DelegationNotice) else Question(question)
    if record:
        record(user)
    history = conversation_history + (user,)
    if context:
        context.active_summary = ("", "")
    observer = current_turn.get()
    if observer and registry and registry.prompt and registry.prompt.sources:
        prompt = registry.prompt
        observer.emit("PromptPrepared", files=len(prompt.sources),
                      blocked=sum(not s.text for s in prompt.sources),
                      truncated=prompt.truncated or any(s.status == "중간 생략" for s in prompt.sources))
    hint = RetryHint()
    continuation = Continuation()
    refreshed = set()
    used_call_ids = set()
    number = retries = attempts = 0
    recovered = False

    def switch():
        nonlocal model, context
        from dataclasses import replace
        model = model.failover()
        if context and context.compressor:
            context = replace(context, compressor=replace(context.compressor, summarize=model.summarize))
        if observer:
            observer.emit("ProviderSwitched", provider=model.provider, model=model.model)

    while (remaining := max_model_calls - number - (registry.delegated_calls if registry else 0)) > 0:
        if iterations.used >= iterations.settings.max_turns:
            if observer:
                observer.reason = "model_call_limit"
            raise TurnError(f"모델 호출 한도 도달 ({iterations.used}회 반복)")
        if max_model_calls == UNLIMITED:
            remaining = UNLIMITED
        routes = getattr(model, "fallbacks", ())
        for _ in routes if isinstance(routes, tuple) else ():
            auth = getattr(model.client, "_hermes_credentials", None)
            if not isinstance(auth, Credentials) or not auth.waiting(model.model):
                break
            switch()
        number += 1
        if registry and budget:
            registry.budget_notice = iterations.notice(budget)
        if registry:
            registry.remaining_calls = remaining
        if observer and observer.control and (steer := observer.control.drain(observer)):
            if registry and guardrails.progress:
                guardrails.progress.history.clear()
                registry.loop_notice = ""
            continuation = Continuation()
            hint = RetryHint()
            history += (steer,)
            if record:
                record(steer)
        budgets = getattr(context, "budgets", None)
        if budgets and hasattr(model, "provider"):
            context.limits = budgets.select(model.provider, model.model)
            if registry:
                registry.model_limits = context.limits
        if context and not attempts:
            # 요약도 같은 턴의 호출이다. 마지막 한 번은 답변에 남겨 둔다.
            allow = remaining > 1 and iterations.settings.max_turns - iterations.used > 1 and not recovered
            # 이어쓰기·수리 안내도 입력 한도를 차지한다. 임시 메시지는 저장하지 않는다.
            temporary = () if registry and registry.depth else hint.rows() + continuation.rows()
            summary_budget = SummaryBudget(number, remaining - 1) if allow else None
            history, used = context.prepare(history + temporary, summary_budget)
            if temporary:
                history = history[:-len(temporary)]
            recovered = False
            number += used
            if registry and used and remaining != UNLIMITED:
                registry.remaining_calls -= used
        request_history = history + hint.rows() + continuation.rows()
        if context and (continuation.text or hint.hint) and context.measure(request_history) > context.limits.budget:
            raise exceeded(context, request_history)
        if budgets and observer and hasattr(model, "provider"):
            raw_size = context.measure(request_history) - budgets.margin
            observer.emit("TokenBudget", route=budgets.active, estimate=raw_size,
                          margin=budgets.margin, budget=context.limits.budget)
        trace(f"모델 호출 {number}")
        if observer:
            observer.start_model(number)
        credentials = getattr(getattr(model, "client", None), "_hermes_credentials", None)
        generation = credentials.generation if isinstance(credentials, Credentials) else None
        try:
            active = continuation.request(model, context.limits if context else None)
            reply = continuation.finish(transcript.invoke(active, request_history))
            continuation = Continuation()
            hint = RetryHint()
        except EmptyResponse as error:
            if observer:
                observer.end_model(None)
            iterations.used += 1
            attempts = 0
            hint.recover(error, getattr(model, "retry", None), observer)
            continue
        except (OutputLimit, BrokenCall) as error:
            if observer:
                observer.end_model(None)
            iterations.used += 1
            attempts = 0
            if isinstance(error, BrokenCall) or error.tools:
                if continuation.text:
                    raise
                cut = isinstance(error, OutputLimit)
                hint.repair(error, getattr(model, "retry", None), observer, truncated=cut)
                if cut and context:
                    ceiling = context.limits.output_reserve
                    if getattr(model, "provider", None) == "anthropic":
                        ceiling = min(ceiling, model.client.max_output)
                    continuation.boost(model.retry, observer, ceiling)
            else:
                continuation.resume(error, getattr(model, "retry", None), observer)
                if error.codex and not error.text.strip() and context:
                    continuation.boost(model.retry, observer, context.limits.output_reserve)
            continue
        except AuthenticationFailed:
            if observer:
                observer.end_model(None)
            if generation is None or credentials in refreshed or not credentials.refresh(model.client, generation):
                raise
            refreshed.add(credentials)
            if observer:
                observer.emit("CredentialRefreshed", provider=model.provider)
            continue
        except retry_utils.TransientError as error:
            if observer:
                observer.end_model(None)
            policy = getattr(model, "retry", None)
            delay = policy.delay(attempts, error) if policy and remaining > 1 and (
                number + (registry.delegated_calls if registry else 0) < max_model_calls) else None
            if delay is None:
                if (getattr(model, "fallbacks", ()) and
                        number + (registry.delegated_calls if registry else 0) < max_model_calls):
                    if credentials and isinstance(error, retry_utils.RateLimited) and error.retry_after:
                        credentials.defer(model.model, error.retry_after)
                        if observer:
                            observer.emit("ProviderCooldown", provider=model.provider, seconds=error.retry_after)
                    switch()
                    attempts = 0
                    continue
                if observer:
                    observer.reason = "api_transient"
                    observer.emit("ApiRetriesExhausted", retries=attempts)
                raise
            attempts += 1
            if observer:
                observer.emit("ApiRetry", attempt=attempts, seconds=delay)
            if budget:
                budget.check(delay)
            retry_utils.wait(delay)
            continue
        except ProviderOverflow:
            attempts = 0
            if observer:
                observer.end_model(None)
            if not context or not registry or not registry.result_budget:
                raise
            left = max_model_calls - number - registry.delegated_calls
            if left < 1 or retries >= registry.result_budget.config.overflow_retries:
                if observer:
                    observer.emit("ContextRecoveryFailed", stage="exhausted")
                raise exceeded(context, history, source="provider")
            size = context.measure(history)
            smaller = trim_outputs(context, history, provider=True)
            if smaller is history and left > 1:
                summary_budget = SummaryBudget(number + 1, left - 1)
                candidate = context.auto_compress(history, size, summary_budget, force=True)
                if candidate is not None:
                    number += summary_budget.used
                    smaller = candidate
            if smaller is history or context.measure(smaller) >= size:
                if observer:
                    observer.emit("ContextRecoveryFailed", stage="no_progress")
                raise exceeded(context, history, source="provider")
            history = smaller
            retries += 1
            recovered = True
            continue
        except (Exception, KeyboardInterrupt):
            if observer:
                observer.end_model(None)
            raise
        iterations.used += 1
        attempts = 0
        if observer:
            observer.end_model("answer" if isinstance(reply, str) else "tool")
            if budgets and hasattr(model, "provider") and observer.last_usage:
                budgets.observe(raw_size, observer.last_usage[0])
                from .turn_proactive_prune import observe
                observe(context, request_history, observer.cached_tokens)
        if observer and observer.control:
            observer.control.poll()
            if observer.control.pending:
                # 이미 끝난 응답일지라도 새 지시에 앞선 도구와 답변은 채택하지 않는다.
                observer.emit("MainResponseSuperseded")
                continue
        if isinstance(reply, str):
            if registry and registry.output_contract:
                left = max_model_calls - number - registry.delegated_calls
                correction = registry.output_contract.check(reply, observer, left)
                if correction:
                    history += (Answer(reply), correction)
                    continue
            if record:
                record(Answer(reply, *context.active_summary) if context else Answer(reply))
            if observer:
                observer.reason = "final_answer"
            return reply

        calls = reply if isinstance(reply, tuple) else (reply,)
        if all(getattr(call, "name", None) == "execute_code" for call in calls):
            iterations.used -= 1
        history = run_tool_batch(history, calls, trace, registry, guardrails, used_call_ids, record)

    if observer:
        observer.reason = "model_call_limit"
    raise TurnError(f"모델 호출 한도 도달 ({max_model_calls}회)")
