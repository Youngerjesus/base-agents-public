"""명시한 스킬과 세션에 고정할 스킬을 같은 형식으로 전달한다."""

import json

from ..tools.registry import ToolRegistry
from .prompt_builder import Source


def render(payload: dict) -> str:
    return "## 선택한 스킬 · 권한 안에서 다음 작업 절차를 적용한다.\n" + json.dumps(payload, ensure_ascii=False)


def auto_load_parts(registry: ToolRegistry) -> list[Source]:
    library = registry.skills
    if not library:
        return []
    sources = []
    for name in library.auto_load:
        if registry.gate.policy.tools.get("skill_view", "allow") != "allow":
            sources.append(Source("스킬/" + name, "", "자동 로딩 차단"))
        elif name not in library.entries:
            sources.append(Source("스킬/" + name, "", "스킬 없음 또는 비활성"))
        else:
            sources.append(Source("스킬/" + name, render(library.view(name)), "자동 로딩"))
    return sources


def invoke(registry: ToolRegistry, name: str) -> str:
    payload = registry.execute("skill_view", {"name": name, "file_path": None})
    return render(json.loads(payload))


def prepare_turn(registry: ToolRegistry) -> None:
    from ..approval.gate import Refused
    from .messages import TurnError
    from .skills_index_delta import changes, visible_index
    from .turn_observer_lifecycle import current_turn

    library = registry.skills
    observer = current_turn.get()
    if not library:
        return
    library.refresh()
    if observer and registry.prompt:
        index = visible_index(registry)
        added, removed = changes(registry.prompt.skill_index, index)
        if index or removed or library.problems:
            observer.emit("SkillIndex", count=len(index), added=len(added), removed=len(removed),
                          blocked=len(library.problems))
        for source in registry.prompt.sources:
            if source.status == "자동 로딩":
                observer.emit("SkillLoaded", skill=source.path.split("/", 1)[1], mode="auto", kind="body",
                              duplicate=False)
    if name := library.requested:
        try:
            request = invoke(registry, name)
            pinned = registry.prompt and any(s.text == request for s in registry.prompt.sources)
            library.invocation = f"이번 요청은 위의 {name} 스킬을 적용한다." if pinned else request
        except (Refused, OSError, ValueError) as exc:
            if observer:
                observer.reason = "skill_unavailable"
            raise TurnError(f"/{name} 스킬을 불러올 수 없습니다. /skills와 /permissions를 확인하세요.") from exc
        if observer:
            observer.emit("SkillLoaded", skill=name, mode="slash", kind="body", duplicate=bool(pinned))
