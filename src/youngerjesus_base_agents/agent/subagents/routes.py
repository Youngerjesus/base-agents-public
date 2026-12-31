"""현재 제공자와 승인된 모델 안에서만 자식의 설정을 선택한다."""

from dataclasses import replace

from ...tools.registry import InvalidToolArguments
from ...tools.toolsets import BUNDLES, TOOLSETS

EFFORTS = ("low", "medium", "high")


def fields(model, settings):
    def choice(values, description):
        return {"type": ["string", "null"], "enum": [None, *sorted(set(values))], "description": description}
    return {
        "model": choice([model, *settings.allowed_models], "자식 모델, 기본 null은 프로필 또는 부모 설정"),
        "reasoning_effort": choice(EFFORTS, "자식 추론 수준, 지정하지 않으면 null"),
        "profile": choice(settings.profiles, "자식 실행 프로필. 기본 null"),
    }


def tools(names):
    return {tool for name in names for part in BUNDLES.get(name, (name,)) for tool in TOOLSETS[part]}


def resolve(model, settings, task, options):
    saved = options.get("route")
    selected = saved or task
    name = selected.get("profile")
    if name is not None and name not in settings.profiles:
        raise InvalidToolArguments("사용할 수 없는 자식 프로필입니다")
    profile = settings.profiles.get(name, {})
    target = selected.get("model") or profile.get("model") or model.model
    effort = selected.get("reasoning_effort") or profile.get("reasoning_effort") or model.reasoning_effort
    if target not in {model.model, *settings.allowed_models} or (saved and saved["provider"] != model.provider):
        raise InvalidToolArguments("현재 제공자와 자식 모델 설정으로 재개할 수 없습니다")
    if saved and (profile.get("model", target) != target or profile.get("reasoning_effort", effort) != effort):
        raise InvalidToolArguments("저장한 자식 프로필과 현재 설정이 다릅니다")
    if profile.get("model", target) != target or profile.get("reasoning_effort", effort) != effort:
        raise InvalidToolArguments("명시한 자식 설정과 프로필이 충돌합니다")
    from ..agent_init_fallback import validate_route
    try:
        validate_route(model.provider, target, effort)
    except ValueError as error:
        raise InvalidToolArguments(str(error)) from error
    options["route"] = dict(model=target, reasoning_effort=effort, provider=model.provider, profile=name)
    common = tools(settings.toolsets) & tools(profile.get("toolsets", settings.toolsets))
    allowed = [group for group, members in TOOLSETS.items() if members <= common]
    return replace(model, model=target, reasoning_effort=effort,
                   fallbacks=() if name or target != model.model else model.fallbacks), sorted(allowed)
