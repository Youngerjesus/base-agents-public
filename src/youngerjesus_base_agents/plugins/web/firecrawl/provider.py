def search(provider, query, limit):
    value = provider.request("https://api.firecrawl.dev/v2/search", data={"query": query, "limit": limit}).json()
    return [(x["url"], x.get("title"), x.get("description")) for x in value["data"]["web"]]


def extract(provider, url, limit):
    from ....agent.web_search_provider import WebError
    value = provider.request("https://api.firecrawl.dev/v2/scrape", data={"url": url, "formats": ["markdown"]}).json()
    if not value.get("success"):
        raise WebError("본문 추출 거절")
    data = value["data"]
    meta = data.get("metadata") or {}
    if int(meta.get("statusCode") or 200) >= 400 or meta.get("error"):
        raise WebError("대상 페이지 접근 실패")
    return meta.get("url") or meta.get("sourceURL") or url, meta.get("title"), data.get("markdown")
