"""권한이 반영된 이번 요청의 명세만 색인한다. 검색에는 모델 호출이 없다."""

from collections import Counter
import re

from .toolsets import TOOLSETS
from .registry import InvalidToolArguments


def build_catalog(definitions):
    catalog = {}
    for item in sorted(definitions, key=lambda d: d["name"]):
        name = item["name"]
        if name in catalog:
            raise ValueError(f"중복된 도구 명세 {name}")
        group = next((key for key, members in TOOLSETS.items() if name in members), "other")
        catalog[name] = dict(name=name, group=group, description=item["description"].split("\n")[0],
                             parameters=item["parameters"])
    return catalog


def listing(catalog, estimate, budget):
    rows = list(catalog.values())
    full = "\n".join(f"{d['name']} ({d['group']}) {d['description']}" for d in rows)
    names = ", ".join(catalog)
    groups = Counter(d["group"] for d in rows)
    counts = ", ".join(f"{g} {n}" for g, n in sorted(groups.items()))
    for form, text in (("descriptions", full), ("names", names), ("counts", counts)):
        if estimate(text) <= budget:
            return form, text
    return "counts", ""


def resolve_search(catalog, queries, limit):
    found = []
    for query in queries:
        q = query.strip().casefold()
        if not q:
            raise InvalidToolArguments("검색어를 입력하세요")
        words = set(re.findall(r"[^\W_]+", q))
        matches = []
        for name, row in catalog.items():
            haystack = f"{name} {row['group']} {row['description']}".casefold()
            score = (name.casefold() == q, q in name.casefold(), sum(w in haystack for w in words))
            if any(score):
                matches.append((score, {k: row[k] for k in ("name", "description", "group")}))
        matches.sort(key=lambda entry: entry[0], reverse=True)
        found.append({"query": query, "matches": [item for _, item in matches[:limit]]})
    return found


def describe(catalog, names):
    return [catalog.get(name, {"name": name, "error": "현재 조회할 수 없는 도구"}) for name in names]
