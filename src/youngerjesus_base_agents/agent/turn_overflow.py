"""한도를 넘긴 대화의 도구 쌍은 유지하고 모델에 보이는 결과만 줄인다."""

from dataclasses import replace
import json

from .context_breakdown import estimate
from .messages import History, Steer, ToolCall, ToolResult, TurnError
from .turn_observer_lifecycle import current_turn


class ProviderOverflow(TurnError):
    """제공자가 입력 한도 초과로 거절한 요청."""


def exceeded(engine, history, *, source="local"):
    size = engine.measure(history)
    if observer := current_turn.get():
        observer.reason = "context_limit"
        last = history[-1] if history else None
        output = estimate({"output": last.output}) if isinstance(last, ToolResult) else None
        observer.emit("ContextLimitExceeded", estimated_input=size, input_budget=engine.limits.budget,
                      last_output=output, source=source)
    origin = "제공자가 요청을 거절했습니다. " if source == "provider" else ""
    return TurnError(f"문맥 한도 초과 — {origin}추정 입력 {size:,} / {engine.limits.budget:,} 토큰. "
                     "질문이나 파일을 줄이거나 /new로 시작하세요.")


def trim_outputs(engine, history: History, *, provider=False) -> History:
    budget = engine.registry.result_budget if engine.registry else None
    if not budget:
        return history
    before = engine.measure(history)
    after = before
    rows = list(history)
    # 추가 지시가 붙어도 바로 앞 읽기 결과는 아직 모델에 전달되지 않았다.
    latest = len(rows) - 1 - int(bool(rows) and isinstance(rows[-1], Steer))
    if latest > 0 and isinstance(rows[latest - 1], ToolCall):
        latest -= 2 * rows[latest - 1].batch_index
    candidates = [i for i, row in enumerate(rows) if i and isinstance(row, ToolResult) and row.success
                  and isinstance(rows[i - 1], ToolCall)]
    for i in sorted(candidates, key=lambda i: len(rows[i].content), reverse=True):
        item, call = rows[i], rows[i - 1]
        if item.archive_id:
            compact = json.dumps({"result_id": item.archive_id, "notice": "read_tool_result로 조회"}, ensure_ascii=False)
            if len(compact) >= len(item.content):
                continue
            rows[i] = replace(item, content=compact)
        elif call.name == "read_tool_result":
            compact = json.dumps({"result_id": call.arguments["result_id"], "notice": "원문 페이지 생략"}, ensure_ascii=False)
            if len(compact) >= len(item.content):
                continue
            rows[i] = replace(item, content=compact)
        else:
            rows[i] = budget.fit(call, item, emergency=True)
        if rows[i] is item:
            continue
        if i >= latest and call.name == "read_file" and engine.registry.files:
            # 이번에 읽은 내용이 처음부터 전달되지 않은 경우에는 편집 근거로 쓸 수 없다.
            engine.registry.files.forget(call.arguments["path"])
        after = engine.measure(tuple(rows))
        if after < before and after <= engine.limits.budget:
            if obs := current_turn.get():
                obs.emit("ContextRecovered", source="provider" if provider else "local", before=before, after=after)
            return tuple(rows)
    # 남은 중간 턴을 요약하면 한도 안에 들어올 수 있다. 줄어든 도구 쌍을 그대로 넘긴다.
    return tuple(rows) if not provider and after < before else history


def fit_summary_input(middle, build, limits, output_tokens):
    """요약 자체가 너무 크면 원문이 세션에 저장된 성공 조회부터 참조로 바꾼다."""
    from .context_compressor_summary import summary_instructions

    def size(text):
        return limits.estimate(summary_instructions(text)) + limits.estimate(text)

    payload = build(middle)
    before = size(payload)
    if before <= limits.window - output_tokens:
        return payload
    rows = list(middle)
    candidates = [i for i, row in enumerate(rows) if i and isinstance(row, ToolResult) and row.success
                  and isinstance(rows[i-1], ToolCall) and rows[i-1].name in {"read_file", "search_files"}]
    changed = 0
    for index in sorted(candidates, key=lambda i: len(rows[i].content), reverse=True):
        row = rows[index]
        pointer = f"[이전 조회 원문은 세션 검색으로 확인 · {row.call_id}]"
        if limits.estimate(pointer) >= limits.estimate(row.content):
            continue
        rows[index] = replace(row, content=pointer)
        changed += 1
        candidate = build(tuple(rows))
        after = size(candidate)
        if after < before and after <= limits.window - output_tokens:
            if observer := current_turn.get():
                observer.emit("SummaryInputRecovered", before=before, after=after, count=changed)
            return candidate
    raise TurnError("요약 입력이 문맥 한도를 초과했습니다. 기존 문맥을 유지합니다.")
