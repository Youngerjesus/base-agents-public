"""현재 위임이 보유한 호출·대기 예산 안에서만 중단된 직속 자식을 재개한다."""

from uuid import uuid4

from ..turn_usage import summarize

CONTINUE = ("일시적인 모델 연결 오류 후 같은 작업을 재개한다. 저장된 도구 실행 결과를 "
            "확인하고 완료한 변경을 반복하지 말고 남은 일만 이어서 답하라.")


def can_resume(agent, observer, error, attempts, stopped, notify):
    registry = agent.registry
    settings = agent.context.settings
    calls = summarize(observer.events)["model_calls"]
    delay = error.retry_after if error.retry_after is not None else settings.auto_resume_delay
    if (registry.depth != 1 or attempts >= settings.auto_resume_attempts
            or calls >= agent.max_model_calls or stopped.is_set()
            or delay > agent.model.retry.max_wait_seconds):
        return False
    if registry.run_budget and registry.run_budget.duration is not None:
        from ..messages import TurnError
        try:
            registry.run_budget.check(delay)
        except TurnError:
            return False
    control = registry.child_control
    if control and control.state()["stop_requested"]:
        return False
    notify("SubagentResumeScheduled", attempt=attempts+1, seconds=delay)
    cancelled = control.wait_stop(delay) if control else stopped.wait(delay)
    return not cancelled and not stopped.is_set()


def advance(session, control):
    session.prior_run = session.run_id
    session.run_id = uuid4().hex
    session.automatic = True
    if control:
        control.change_run(session.run_id)


def combine(entries):
    final = entries[-1].copy()
    if len(entries) > 1:
        final["auto_resumes"] = len(entries) - 1
        final["api_calls"] = sum(entry["api_calls"] for entry in entries)
        final["tool_trace"] = [tool for entry in entries for tool in entry["tool_trace"]]
        for key in ("input", "output"):
            values = [entry["tokens"][key] for entry in entries]
            final["tokens"][key] = None if None in values else sum(values)
    return final
