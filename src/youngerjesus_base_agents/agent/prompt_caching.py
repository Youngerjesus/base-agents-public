"""고정 프롬프트와 세션을 기준으로 Responses 캐시 라우팅 힌트를 만든다."""

from hashlib import sha256
import json


def cache_key(scope, provider, model, prompt, tools):
    if provider != "openai" or not scope or prompt is None:
        return None
    canonical = json.dumps(
        [scope, provider, model, prompt.stable, prompt.context, prompt.memory, prompt.skill_index,
         sorted(tools, key=lambda item: item["name"])],
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )
    return sha256(canonical.encode()).hexdigest()
