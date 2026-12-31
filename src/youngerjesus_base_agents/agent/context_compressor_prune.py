"""오래된 도구 결과의 복사본만 줄인다. 호출 ID와 제공자 항목은 유지한다."""

from dataclasses import replace

from .messages import FileResult, History, ReadFile, ToolCall, ToolResult


def prune_old_tool_results(history: History, min_chars: int) -> History:
    seen = set()
    output = list(history)
    for index in range(len(history) - 1, 0, -1):
        row, call = history[index], history[index - 1]
        if not isinstance(row, (ToolResult, FileResult)) or len(row.content) < min_chars:
            continue
        if isinstance(row, ToolResult) and not row.success:
            continue
        if isinstance(call, ToolCall):
            name, path = call.name, call.arguments.get("path")
        elif isinstance(call, ReadFile):
            name, path = "read_file", str(call.path)
        else:
            continue
        label = f"{name} {path}" if path else name
        reason = "중복 결과" if row.content in seen else "이전 결과"
        seen.add(row.content)
        notice = f"[{label} · {reason} {len(row.content):,}자 · 원문은 세션 기록에 보관]"
        if isinstance(row, ToolResult) and row.archive_id:
            notice = f"[{label} · read_tool_result 원문 참조 {row.archive_id}]"
        if len(notice) < len(row.content):
            output[index] = replace(row, content=notice)
    return tuple(output)


def prune_completed(history, completed, settings):
    """진행 중인 턴과 최근 턴은 그대로 둔다. 중복 묶음의 최신 본문은 남긴다."""
    from collections import Counter
    from hashlib import sha256

    if not completed:
        return history, 0, 0
    boundary = len(completed)
    remaining = settings.tail_turns
    from .messages import Question, Steer
    for i in range(len(completed) - 1, -1, -1):
        row = completed[i]
        if isinstance(row, Question) and not isinstance(row, Steer):
            remaining -= 1
            boundary = i
            if not remaining:
                break
    candidates = {}
    for i in range(1, len(completed)):
        call, result = history[i-1:i+1]
        if (not isinstance(call, ToolCall) or call.name not in {"read_file", "search_files", "read_tool_result"}
                or not isinstance(result, ToolResult) or not result.success or result.archive_id
                or len(result.content) < min(settings.duplicate_min_chars, settings.prune_min_chars)):
            continue
        candidates[i] = (call.name, sha256(result.content.encode()).digest())
    counts = Counter(candidates.values())
    latest = {}
    output = list(history)
    old = duplicates = 0
    for index, key in reversed(candidates.items()):
        row = history[index]
        duplicate = key in latest and len(row.content) >= settings.duplicate_min_chars
        latest.setdefault(key, row.call_id)
        if index >= boundary:
            continue
        if duplicate:
            notice = f"[중복 결과 · 동일 원문은 {latest[key]} 참조]"
        elif counts[key] == 1 and len(row.content) >= settings.prune_min_chars:
            notice = f"[이전 {key[0]} 결과 {len(row.content):,}자 · 원문은 세션 검색으로 확인]"
        else:
            continue
        if len(notice) < len(row.content):
            output[index] = replace(row, content=notice)
            duplicates += int(duplicate)
            old += int(not duplicate)
    return tuple(output), old, duplicates
