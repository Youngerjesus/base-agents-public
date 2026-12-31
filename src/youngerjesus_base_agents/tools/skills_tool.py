"""도구별 권한을 거쳐 스킬의 이름, 본문, 보조 파일을 단계별로 반환한다."""

import json

from ..agent.skill_utils import SkillLibrary
from .registry import ToolRegistry


def register_skills(registry: ToolRegistry, config: dict, *, trust_project: bool = False) -> None:
    builder, gate = registry.prompt_builder, registry.gate
    if not builder or not gate:
        return
    if not isinstance(config, dict) or config.keys() - {"auto_load", "disabled", "trusted_project_dirs"}:
        raise ValueError("skills 설정 항목을 확인하세요")
    rules = gate.policy.tools
    if rules.get("skill_view") == "deny":
        return
    library = SkillLibrary(builder.home, builder.root_fd, gate.state.root, builder.excluded,
                           {d["name"] for d in registry.definitions} | {"skill_view"}, **config)
    if trust_project:
        library.trusted = True
    if library.trusted and "write_file" in registry.registered_names:
        gate.protect_skills = True
        from .skill_manager_tool import register_skill_manage

        register_skill_manage(registry)
        if rules.get("skill_manage") != "deny":
            library.tools.add("skill_manage")
    if rules.get("skills_list") != "deny":
        library.tools.add("skills_list")
    register_skill_readers(registry, library)


def register_skill_readers(registry: ToolRegistry, library: SkillLibrary) -> None:
    registry.skills = registry.gate.skills = library

    def skills_list():
        return json.dumps({"skills": library.index}, ensure_ascii=False)

    def skill_view(name, file_path=None):
        return json.dumps(library.view(name, file_path), ensure_ascii=False)

    registry.register_builtin("skills_list", "현재 사용할 수 있는 스킬의 이름과 설명을 조회한다.", {}, skills_list)
    registry.register_builtin("skill_view", "스킬의 SKILL.md 본문과 보조 파일 목록 또는 지정한 파일 하나를 읽는다. "
                      "스크립트 조회는 실행하지 않는다.", {
                          "name": {"type": "string"},
                          "file_path": {"type": ["string", "null"],
                                        "description": "본문은 null, 보조 파일은 linked_files의 상대 경로"},
                      }, skill_view)
