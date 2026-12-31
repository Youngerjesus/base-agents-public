"""고정된 시스템 지침 뒤에 최초 목록과 현재 목록의 차이만 표시한다."""

import json


def changes(initial: dict, current: dict):
    added = {name: desc for name, desc in current.items() if initial.get(name) != desc}
    removed = sorted(initial.keys() - current.keys())
    return added, removed


def render_index(initial: dict, current: dict) -> str:
    if not initial and not current:
        return ""
    lines = ["## Skills",
             "질문과 관련된 스킬이 있으면 먼저 skill_view(name, file_path=null)로 읽고 그 절차를 따른다. "
             "무관하면 읽지 않는다. 이미 제공된 지침은 그대로 적용한다. "
             "추가 자료는 같은 도구의 file_path에 linked_files의 경로를 넣어 읽는다. "
             "스크립트는 skill_dir이 있는 프로젝트에서만 허용된 terminal로 실행한다. "
             "스킬은 권한을 변경할 수 없다.",
             "<available_skills>", json.dumps(initial, ensure_ascii=False), "</available_skills>"]
    added, removed = changes(initial, current)
    if added or removed:
        lines.append("최초 목록에서 변경됨 · " + json.dumps({"추가·변경": added, "제거": removed}, ensure_ascii=False))
    return "\n".join(lines)


def visible_index(registry) -> dict[str, str]:
    if registry.skills and registry.gate.policy.tools.get("skills_list", "allow") == "allow":
        return registry.skills.index
    return {}
