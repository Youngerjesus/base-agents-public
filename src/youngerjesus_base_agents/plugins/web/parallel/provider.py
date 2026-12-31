import json

from ..keyless_mcp import mcp_call, SESSION


def search(provider, query, limit):
    value = mcp_call(provider, "web_search", {"objective": query, "search_queries": [query], "session_id": SESSION})
    return [(x["url"], x.get("title"), " ".join(x.get("excerpts") or [])) for x in json.loads(value)["results"]]


def extract(provider, url, limit):
    from ....agent.web_search_provider import WebError
    value = mcp_call(provider, "web_fetch", {"urls": [url], "objective": "Full page content", "session_id": SESSION})
    data = json.loads(value)
    if not data.get("results"):
        raise WebError("대상 페이지 접근 실패" if data.get("errors") else "본문 없음")
    item = data["results"][0]
    full = item.get("full_content") or item.get("content")
    return item.get("url") or url, item.get("title"), full or "\n\n".join(item.get("excerpts") or []), not full
