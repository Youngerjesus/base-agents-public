"""모델에는 한 가지 operations 배열과 작업별로 구분된 인자만 제공한다."""

from .registry import ToolRegistry
from .skill_manager_batch import apply_batch


def _operation(action, **fields):
    text = {"type": "string"}
    props = {"action": {"type": "string", "enum": [action]}, "name": text, **fields}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def register_skill_manage(registry: ToolRegistry, *, propose=None) -> None:
    text = {"type": "string"}
    path = {"type": "string", "description": "스킬 폴더 기준 references/, scripts/, templates/, assets/ 아래 경로"}
    body = {"type": "string", "description": "name과 description이 있는 YAML 헤더(---로 감쌈)와 본문 전체"}
    patch = dict(old_string=text, new_string=text)
    operations = {"type": "array", "items": {"anyOf": [
        _operation("create", content=body),
        _operation("patch", **patch),
        _operation("patch", file_path=path, **patch),
        _operation("patch", content=body),
        _operation("write_file", file_path=path, file_content=text),
        _operation("remove_file", file_path=path),
        _operation("delete"),
    ]}}
    if propose is not None:
        operations["items"]["anyOf"] = [
            op for op in operations["items"]["anyOf"]
            if op["properties"]["action"]["enum"][0] in {"create", "patch", "write_file"}
        ]
        registry.register_builtin(
            "skill_manage", "승인 대기용 변경안 한 묶음만 준비한다. 원본은 변경하지 않는다. "
            "기존 파일은 이번 검토에서 먼저 읽어야 한다. reason에 절차와 검증 근거, evidence에 근거 번호를 쓴다.",
            {"operations": operations, "reason": text, "evidence": {"type": "array", "items": text}}, propose,
        )
        return
    registry.register_builtin(
        "skill_manage",
        "신뢰한 프로젝트 skills/ 안의 스킬을 한 번 승인받아 묶음으로 변경한다. "
        "create로 skills/<name>/SKILL.md를 만들고 이어서 write_file로 보조 파일을 작성한다. "
        "patch는 고유한 원문 교체(기본 SKILL.md) 또는 본문 전체 재작성이다. "
        "remove_file은 보조 파일만, delete는 스킬 전체를 단독으로 삭제한다. 스크립트는 실행하지 않는다.",
        {"operations": operations}, apply_batch,
    )
