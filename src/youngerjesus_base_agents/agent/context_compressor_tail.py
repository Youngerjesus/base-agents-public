"""압축 뒤 남기는 최근 이력을 모델 창과 실제 압축 문턱에 맞춘다."""

from dataclasses import replace

from .messages import ToolCall, ToolResult


def lean_tail_budget(settings, limits):
    share = int(settings.trigger(limits) * settings.tail_trigger_share)
    window = int(limits.window * settings.tail_window_share)
    return min(share, max(settings.tail_floor, min(settings.tail_cap, window)))


def demote_stale_tail_tools(history, settings):
    """최근 N회 도구 묶음은 전부 남기고 더 오래된 큰 조회만 참조로 바꾼다."""
    starts = [i for i, x in enumerate(history) if isinstance(x, ToolCall) and not x.batch_index]
    if len(starts) <= settings.tail_tool_rounds:
        return history
    rows = list(history)
    for i in range(1, starts[-settings.tail_tool_rounds]):
        call, result = history[i-1:i+1]
        if (not isinstance(call, ToolCall) or not isinstance(result, ToolResult)
                or not result.success or result.exclude_recall or call.name == "session_search"
                or len(result.content) < settings.tail_min_chars):
            continue
        if result.archive_id:
            pointer = f"read_tool_result · {result.archive_id}"
        else:
            pointer = f"session_search · current · role_filter=tool · {call.name}"
        text = f"[이전 결과 {len(result.content):,}자 · {pointer}]"
        if len(text) < len(result.content):
            rows[i] = replace(result, content=text)
    return tuple(rows)
