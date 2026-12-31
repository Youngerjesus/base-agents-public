"""턴의 원 이벤트에서 실행 횟수와 모델 사용량을 집계한다."""

from collections import Counter

from .usage_pricing import breakdown


def summarize(events: list[dict]) -> dict:
    children = [row["child"] for row in events if row["event"] == "SubagentEvent"]
    # 상위 관측자는 자손의 사건을 직속 자식의 사건 안에서 한 번씩 받는다.
    for row in children:
        if row["event"] == "SubagentEvent":
            children.append(row["child"])
    events = events + children
    counts = Counter(row["event"] for row in events)
    responses = [row for row in events if row["event"] in ("ModelCallCompleted", "ModelCallFailed")]
    usage_complete = bool(responses) and len(responses) == counts["ModelCallStarted"] and all(
        row["input_tokens"] is not None and row["output_tokens"] is not None for row in responses
    )
    approvals = [row for row in events if row["event"] == "ApprovalResolved"]
    decisions = Counter(row["decision"] for row in events if row["event"] == "PermissionEvaluated")
    rpc = [row for row in events if row["event"] == "CodeToolRequested"]
    cache = Counter(row["cache"] for row in events if row["event"] == "WebResult")
    detail = {}
    if counts["WebRequest"] or cache:
        detail.update(web_requests=counts["WebRequest"], web_cache_hits=cache["hit"],
                      web_shared=cache["shared"], web_rescues=counts["WebRescue"])
    if rpc or detail:
        detail["requests_by_tool"] = dict(Counter(row["tool"] for row in events
                                                  if row["event"] in ("ToolCallRequested", "CodeToolRequested")))
        detail["rpc_calls"] = len(rpc)
    return {
        **detail,
        **breakdown(responses, counts["ModelCallStarted"]),
        "approval_requests": counts["ApprovalRequested"],
        "approval_wait_seconds": sum(row["wait_seconds"] for row in approvals),
        "user_denials": sum(row["answer"] == "deny" for row in approvals),
        "auto_allowed": decisions["allow"],
        "policy_blocks": decisions["deny"],
        "refused_retries": decisions["skip"],
        "model_calls": counts["ModelCallStarted"],
        **({"subagent_calls": sum(row["event"] == "ModelCallStarted" for row in children)} if children else {}),
        "tool_requests": counts["ToolCallRequested"],
        "tool_successes": counts["ToolCallCompleted"],
        "tool_failures": counts["ToolCallFailed"],
        "tool_skipped": counts["ToolCallSkipped"],
        "repeated_calls": sum(row.get("repeat_of") is not None for row in events),
        "input_tokens": sum(row["input_tokens"] for row in responses) if usage_complete else None,
        "output_tokens": sum(row["output_tokens"] for row in responses) if usage_complete else None,
    }
