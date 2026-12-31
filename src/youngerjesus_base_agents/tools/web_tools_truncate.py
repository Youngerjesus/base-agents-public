"""일반 도구 예산으로 다시 줄이더라도 페이지별 주소와 복구 ID는 보존한다."""

from dataclasses import replace
import json

from ..agent.messages import TurnError
from ..agent.turn_observer_lifecycle import current_turn
from .results import _json, _prefix


def fit_extract(budget, result, batch_size, emergency):
    data = json.loads(result.content)
    pages = data["results"]
    cap = budget.config.per_tool.get("web_extract", budget.config.max_chars)
    tokens = budget.tokens // batch_size
    limit = data["char_limit"] if not emergency else 0

    def fits(value):
        return len(value) <= cap and budget.engine.limits.estimate(_json(value)) <= tokens

    def render(size, save=False):
        trimmed = []
        for page in pages:
            text = page["content"]
            if page.get("error") or len(text) <= size:
                trimmed.append(page)
                continue
            ref = page.get("result_id")
            if not ref and save:
                ref = budget._save("web_extract", text)
                if obs := current_turn.get():
                    obs.tool_event("ToolResultStored", tool="web_extract", total=len(text), sent=size,
                                   emergency=emergency)
            marker = "\n… [중간 생략] …\n"
            head = max(0, size-len(marker)) // 2
            preview = text[:head] + marker + text[-head:] if head else ""
            trimmed.append(page | {"result_id": ref or "0"*32, "content": preview,
                                   "stored_chars": page.get("stored_chars", len(text)),
                                   "recovery": "read_tool_result(result_id, offset=0, pattern=검색어)"})
        return _json(data | {"results": trimmed})

    if fits(render(limit)):
        size = limit
    elif fits(render(0)):
        size = _prefix(limit, lambda n: fits(render(n)))
    else:
        raise TurnError("웹 출처와 복구 ID를 표시할 문맥 예산이 부족합니다")
    text = render(size, save=True)
    return result if emergency and len(text) >= len(result.content) else replace(result, content=text)
