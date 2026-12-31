"""자식 최종 답변과 관측한 실행 상태만 반환한다."""

from ...approval.detection.secrets import safe_text
from ..turn_usage import summarize


def result_entry(observer, model: str, answer: str, task_index: int) -> dict:
    metrics = summarize(observer.events)
    tools = {}
    for row in observer.events:
        if row["event"] == "ToolCallRequested":
            tools[row["tool_id"]] = {"tool": row["tool"], "status": "interrupted"}
        elif row["event"] in {"ToolCallCompleted", "ToolCallFailed", "ToolCallSkipped"}:
            tools[row["tool_id"]]["status"] = row["error_type"] or "ok"
        elif row["event"] == "CommandResult":
            tools[row["tool_id"]].update(status=row["status"], exit_code=row["exit_code"])
    reason = observer.reason
    if not safe_text(answer):
        answer = ""
        if reason != "interrupted":
            reason = "sensitive_output"
    result = {
        "task_index": task_index,
        "subagent_id": observer.turn_id,
        "status": "completed" if reason == "final_answer" else "interrupted" if reason == "interrupted" else "failed",
        "exit_reason": reason,
        "truncated": reason == "model_call_limit",
        "summary": answer,
        "model": model,
        "api_calls": metrics["model_calls"],
        "tokens": {"input": metrics["input_tokens"], "output": metrics["output_tokens"]},
        "tool_trace": list(tools.values()),
    }
    if reason == "context_limit":
        limit = next(row for row in reversed(observer.events) if row["event"] == "ContextLimitExceeded")
        result["context_limit"] = {key: limit[key] for key in ("estimated_input", "input_budget", "last_output")}
        if limit.get("source") == "storage":
            result["error"] = ("대용량 " + result["tool_trace"][-1]["tool"] +
                               " 결과의 원문 보관에 실패했고 입력 한도도 넘었다. 범위를 좁혀라.")
        elif (limit["last_output"] or 0) > limit["input_budget"]:
            result["error"] = (
                f"마지막 {result['tool_trace'][-1]['tool']} 결과 하나가 입력 한도를 초과해 모델에 전달되지 않았다. "
                "부모와 새 자식도 한도가 같다. 답변 길이를 줄여도 같은 원문 전체를 읽으면 다시 실패한다. "
                "조사 범위를 좁히거나 더 작은 근거를 찾아라. 재위임할 때에는 이 제약을 알려라."
            )
    return result
