HEADERS = {"X-Keenable-Title": "base-agent"}


def search(provider, query, limit):
    value = provider.request("https://api.keenable.ai/v1/search/public", headers=HEADERS,
                             data={"query": query, "max_results": limit}).json()
    return [(x["url"], x.get("title"), x.get("snippet") or x.get("description")) for x in value["results"]]


def extract(provider, url, limit):
    value = provider.request("https://api.keenable.ai/v1/fetch/public", headers=HEADERS, params={"url": url}).json()
    return value.get("url") or url, value.get("title"), value.get("content")
