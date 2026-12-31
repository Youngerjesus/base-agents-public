"""기존 CLI 명령 우선. 스킬 목록을 로컬에서 조회하거나 이번 질문에만 적용한다."""

import json
import re

from ..approval.gate import Refused
from ..tools.registry import ToolRegistry

RESERVED = {"config", "tools", "agents", "memory", "improve", "benchmark", "curator", "experience", "help", "history", "sessions", "new", "reset", "resume", "exit", "quit", "prompt",
            "context", "compress", "permissions", "yolo", "todo", "search", "search-page", "skills", "refine", "review"}


def command_name(line: str) -> str | None:
    word = line.split(maxsplit=1)[0] if line.strip() else ""
    if re.fullmatch(r"/[\w-]+", word) and word[1:] not in RESERVED:
        return word[1:]
    return None


def report(registry: ToolRegistry | None) -> str:
    if not registry or not registry.skills:
        return "현재 모드 또는 읽기 정책에서 스킬을 사용할 수 없습니다."
    library = registry.skills
    try:
        listed = json.loads(registry.execute("skills_list", {}))["skills"]
    except (Refused, PermissionError):
        return "스킬 목록 조회가 허용되지 않았습니다."
    finally:
        registry.gate.state.end_turn()
    rows = [f"사용 가능한 스킬 {len(listed)}개"]
    for name, desc in listed.items():
        command = f"/{name}" if name not in RESERVED else f"{name} (내장 명령 우선)"
        rows.append(f"{command} · {desc} · {library.entries[name].label}")
    rows.extend(library.problems)
    if registry.prompt:
        rows.extend(f"{s.path} · {s.status}" for s in registry.prompt.sources if s.path.startswith("스킬/"))
    return re.sub(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]", "�", "\n".join(rows))
