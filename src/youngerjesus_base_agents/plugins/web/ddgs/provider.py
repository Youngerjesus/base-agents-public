"""DDGS의 검색 전용 경로. 자동 다중 엔진 전송은 사용하지 않는다."""

from ....agent.web_search_provider import WebError


def search(provider, query, limit):
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException
    try:
        with DDGS(timeout=provider.timeout) as client:
            data = client.text(query, max_results=limit, backend="duckduckgo")
        return [(x["href"], x["title"], x.get("body")) for x in data]
    except DDGSException as exc:
        raise WebError("DDGS 검색 실패", True) from exc
