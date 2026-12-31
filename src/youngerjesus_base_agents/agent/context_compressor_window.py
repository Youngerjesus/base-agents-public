"""완료된 턴 단위로 경계를 잡아 도구 호출과 결과가 분리되지 않게 한다."""

from dataclasses import dataclass

from .context_compressor_prune import prune_old_tool_results
from .messages import History, Summary


@dataclass(frozen=True)
class Checkpoint:
    head: int
    through: int  # 요약에 포함한 마지막 완료 턴의 순번(1부터)
    prune_min_chars: int
    summary: str
    anchors: str = ""  # 원문에서 다시 계산하며 요약 모델에 복사하지 않는다.

    def validate(self, total: int) -> None:
        if (any(type(n) is not int for n in (self.head, self.through, self.prune_min_chars))
                or not 0 < self.head < self.through < total or self.prune_min_chars < 1
                or not isinstance(self.summary, str) or not self.summary.strip()):
            raise ValueError("세션 압축 상태가 올바르지 않습니다")

    def project(self, turns: list[History], settings=None) -> History:
        self.validate(len(turns))
        head = prune_old_tool_results(flatten(turns[:self.head]), self.prune_min_chars)
        tail = flatten(turns[self.through:])
        if settings and settings.tail_mode == "lean":
            from .context_compressor_tail import demote_stale_tail_tools
            tail = demote_stale_tail_tools(tail, settings)
        return head + (Summary(self.summary + self.anchors),) + tail


def flatten(turns: list[History]) -> History:
    return tuple(item for turn in turns for item in turn)


def middle_window(turns: list[History], previous: Checkpoint | None, head: int, tail: int) -> History:
    start = previous.through if previous else head
    return flatten(turns[start:len(turns) - tail]) if len(turns) > start + tail else ()


def protected_tail(turns, old, head, cfg, limits, measure, pending):
    """최소 보호 구간 뒤에서부터 예산 안에 들어오는 완료 턴을 추가한다."""
    start = old.through if old else head
    tail = cfg.tail_turns
    if start + tail + 1 >= len(turns):
        return tail
    base = measure(())
    available = limits.budget - measure(flatten(turns[:head]) + pending) - min(cfg.summary_tokens, limits.output_reserve)
    if cfg.tail_mode == "lean":
        from .context_compressor_tail import lean_tail_budget
        # 짧은 대화를 수동으로 갱신할 때도 새 요약 한 건만큼의 원문을 우선 확보한다.
        # 최근 최소 턴은 이 조건과 무관하게 보존한다.
        new_tokens = measure(flatten(turns[start:])) - base
        target = min(available, lean_tail_budget(cfg, limits),
                     new_tokens - min(cfg.summary_tokens, limits.output_reserve))
    else:
        target = min(available, int((measure(flatten(turns[start:])) - base) * cfg.tail_fraction))
    used = measure(flatten(turns[-tail:])) - base
    while tail + start + 1 < len(turns):
        extra = measure(turns[-tail-1]) - base
        if used + extra > target:
            break
        used += extra
        tail += 1
    return tail


def split_pending(pending):
    """진행 중인 턴의 최신 호출 묶음 전체와 모든 추가 지시는 보존한다."""
    from .messages import Question, ToolCall, ToolResult

    groups = [i for i, item in enumerate(pending) if isinstance(item, ToolCall) and not item.batch_index]
    if len(groups) < 2:
        return None
    cut = groups[-1]
    previous = next((x.text for x in pending[:cut] if isinstance(x, Summary)), "")
    keep = tuple(x for x in pending[:cut] if isinstance(x, Question))
    middle = tuple(x for x in pending[:cut] if isinstance(x, (ToolCall, ToolResult)))
    return previous, keep, middle, pending[cut:]


def active_summary(text, rows):
    from .messages import ActiveSummary, ToolCall, ToolResult
    reads = [name for x in rows if isinstance(x, ActiveSummary) for name in x.reads]
    for call, result in zip(rows, rows[1:]):
        if (isinstance(call, ToolCall) and isinstance(result, ToolResult) and call.name == "read_file"
                and result.success and not result.archive_id and call.arguments.get("offset") is None
                and call.arguments.get("limit") is None and isinstance(call.arguments.get("path"), str)):
            reads.append(call.arguments["path"])
    return ActiveSummary(text, tuple(reads))


def project_turn(turn):
    from .messages import Question, ToolCall
    answer = turn[-1]
    if not answer.tool_summary:
        return turn
    for i, row in enumerate(turn):
        if isinstance(row, ToolCall) and not row.batch_index and row.call_id == answer.keep_from:
            return tuple(x for x in turn[:i] if isinstance(x, Question)) + (active_summary(answer.tool_summary, turn[:i]),) + turn[i:]
    raise ValueError("현재 턴 요약의 도구 경계를 찾지 못했습니다")
