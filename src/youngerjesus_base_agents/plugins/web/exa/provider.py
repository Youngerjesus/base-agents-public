import re

from ..keyless_mcp import mcp_call
from ....agent.web_search_provider import WebError


def search(provider, query, limit):
    args = {"query": query, "numResults": limit}
    if provider.key:
        value = provider.request("https://api.exa.ai/search", headers={"x-api-key": provider.key},
                                 data=args | {"contents": {"highlights": True}}).json()
        return [(x["url"], x.get("title"), " ".join(x.get("highlights") or [])) for x in value["results"]]
    text = mcp_call(provider, "web_search_exa", args)
    rows = []
    for block in re.split(r"(?m)^(?=Title:)", text):
        url = re.search(r"(?m)^URL:\s*(https?://\S+)", block)
        if url:
            title = block.splitlines()[0].removeprefix("Title:").strip()
            rows.append((url[1], title, block.partition("Highlights:")[2].strip(" \n-")))
    if not rows and "no results" not in text.lower():
        raise WebError("검색 응답 형식 오류")
    return rows


def extract(provider, url, limit):
    if provider.key:
        data = provider.request("https://api.exa.ai/contents", headers={"x-api-key": provider.key},
                                data={"urls": [url], "text": True}).json()
        if not data.get("results"):
            raise WebError("본문 없음")
        item = data["results"][0]
        return item.get("url") or url, item.get("title"), item.get("text")
    text = mcp_call(provider, "web_fetch_exa", {"urls": [url]})
    title = re.search(r"(?m)^(?:# |Title: *)(.+)$", text)
    final = re.search(r"(?m)^URL: *(https?://\S+)", text)
    return final[1] if final else url, title[1] if title else "", text
