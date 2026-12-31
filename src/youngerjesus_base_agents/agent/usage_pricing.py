"""실제 사용량과 설정 단가를 계산한다. 미보고 요청을 무료로 가정하지 않는다."""

from decimal import Decimal
from math import isfinite


def rates(config, defaults):
    usage = config.get("usage", {})
    prices = usage.get("prices", {}) if isinstance(usage, dict) else None
    if not isinstance(prices, dict):
        raise ValueError("usage.prices는 제공자/모델별 표여야 합니다")
    base = defaults["skill_evaluation"]["prices"]
    result = {"openai/" + model: values for model, values in base.items()}
    for key, table in prices.items():
        if (not isinstance(table, dict) or "/" not in key
                or not {"input_per_million", "output_per_million"} <= table.keys()
                or table.keys() - {"input_per_million", "output_per_million", "cached_per_million", "write_per_million"}
                or any(type(x) not in (float, int) or not isfinite(x) or x < 0 for x in table.values())):
            raise ValueError("usage.prices의 입력·출력 및 캐시 단가를 확인하세요")
        result[key] = table
    return result


def estimate(table, inputs, outputs, cached, written):
    if not table or inputs is None or outputs is None:
        return None
    if (cached or 0) + written > inputs or min(inputs, outputs, cached or 0, written) < 0:
        return None
    rate = table["input_per_million"]
    total = (Decimal(str(rate)) * (inputs - (cached or 0) - written)
             + Decimal(str(table.get("cached_per_million", rate))) * (cached or 0)
             + Decimal(str(table.get("write_per_million", rate))) * written
             + Decimal(str(table["output_per_million"])) * outputs)
    return float(total / 1_000_000)


def breakdown(responses, calls):
    groups = {}
    for row in responses:
        if "provider" not in row:
            continue
        key = row["provider"], row["model"], row["actor"], row["usage_purpose"]
        group = groups.setdefault(key, dict(zip(("provider", "model", "actor", "purpose"), key)) |
                                  dict(calls=0, input_tokens=0, output_tokens=0, cached_tokens=0,
                                       cache_write_tokens=0, estimated_usd=0.0))
        group["calls"] += 1
        for name in ("input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens", "estimated_usd"):
            if group[name] is None or row.get(name) is None:
                group[name] = None
            elif name == "estimated_usd":
                group[name] = float(Decimal(str(group[name])) + Decimal(str(row[name])))
            else:
                group[name] += row[name]
    if not groups:
        return {}
    unknown = calls - sum(g["calls"] for g in groups.values() if g["estimated_usd"] is not None)
    total = None if unknown else float(sum(Decimal(str(g["estimated_usd"])) for g in groups.values()))
    return dict(usage_by_model=list(groups.values()), estimated_usd=total)
