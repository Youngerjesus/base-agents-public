"""한 작업에서 같은 버전을 여러 번 열어도 결과와 토큰 집계는 한 번만 한다."""

from collections import Counter, defaultdict
import json


def usage(store, prices):
    rows = store.db.execute(
        """SELECT e.id,e.outcome,t.data FROM experiences e JOIN experience_turns t
        ON t.experience=e.id WHERE e.workspace=? ORDER BY t.rowid""",
        (store.workspace,),
    )
    stats, tasks = defaultdict(Counter), defaultdict(set)
    for key, outcome, data in rows:
        turn = json.loads(data)
        versions = set()
        for event in turn["events"]:
            if event["event"] != "SkillLoaded" or not event.get("project"):
                continue
            group = event["skill"], event["version"]
            counts = stats[group]
            counts["views"] += 1
            counts[event["mode"]] += 1
            counts["last"] = max(counts["last"], turn.get("at", 0))
            versions.add(group)
        for group in versions:
            counts = stats[group]
            counts["uses"] += 1
            if key not in tasks[group]:
                tasks[group].add(key)
                counts["tasks"] += 1
                counts[outcome] += 1
            info = turn["metrics"]
            rate = prices.get(turn["model"])
            for side in ("input", "output"):
                n = info.get(side + "_tokens")
                counts["tokens"] += n or 0
                if n is None or not rate:
                    counts["unpriced"] += 1
                else:
                    counts["usd"] += n * rate[side + "_per_million"] / 1e6
    return stats
