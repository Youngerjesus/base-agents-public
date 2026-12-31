"""입력 예산에 맞는 가장 긴 연속 구간을 골라 이전 요약에 이어 붙인다."""

from dataclasses import dataclass, replace
from sys import maxsize

from .context_compressor_summary import summary_input, summary_instructions
from .messages import Answer, Question, Summary, ToolCall, ToolResult, FileResult, TurnError
from .turn_observer_lifecycle import current_turn
from .turn_overflow import fit_summary_input


@dataclass
class SummaryBudget:
    first: int
    limit: int = maxsize
    used: int = 0

    def take(self):
        if self.used >= self.limit:
            raise TurnError("요약 호출 예산 부족 — 기존 문맥을 유지합니다")
        self.used += 1
        return self.first + self.used - 1


def _largest(n, fits):
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _next(rows, build, limits, output):
    def fits(items):
        payload = build(items)
        return limits.estimate(summary_instructions(payload)) + limits.estimate(payload) <= limits.window - output

    if fits(rows):
        return build(rows), ()
    # 대용량 읽기 한 건은 먼저 검색 가능한 참조로 바꾼다. 작은 자료는 버리지 않는다.
    if any(isinstance(x, ToolResult) and limits.estimate(x.content) >= limits.window - output for x in rows):
        try:
            return fit_summary_input(rows, build, limits, output), ()
        except TurnError:
            pass
    ends = [i for i, row in enumerate(rows) if i and not isinstance(row, (ToolResult, FileResult))
            and not (isinstance(row, ToolCall) and row.batch_index)] + [len(rows)]
    count = _largest(len(ends), lambda n: fits(rows[:ends[n-1]]))
    if count:
        end = ends[count-1]
        return build(rows[:end]), rows[end:]
    first = rows[0]
    if type(first) in (Question, Answer, Summary):
        length = _largest(len(first.text), lambda n: fits((replace(first, text=first.text[:n]),)))
        if length:
            return build((replace(first, text=first.text[:length]),)), (replace(first, text=first.text[length:]),) + rows[1:]
    # 불가분인 도구 묶음이나 부가 정보만으로도 한도를 넘으면 명시적으로 종료한다.
    return fit_summary_input(rows[:ends[0]], build, limits, output), rows[ends[0]:]


def summarize_chunks(compressor, rows, previous, hints, limits, budget, *, child_tools=None, control=None, active_turn=False):
    if isinstance(budget, int):
        budget = SummaryBudget(budget)
    settings = compressor.settings
    output = min(settings.summary_tokens, limits.output_reserve)
    cap = settings.chunk_input_tokens
    if cap:
        limits = replace(limits, window=min(limits.window, cap + output), output_reserve=output)
    while rows:
        if control:
            control.check()

        def build(part):
            return summary_input(previous, part, hints, child_tools=child_tools, active_turn=active_turn)
        payload, rows = _next(rows, build, limits, output)
        number = budget.take()
        if observer := current_turn.get():
            observer.emit("SummaryChunk", index=budget.used, more=bool(rows),
                          input_estimate=limits.estimate(summary_instructions(payload)) + limits.estimate(payload),
                          budget=limits.window-output)
        previous = compressor.summarize_window(payload, limits, number)
    return previous
