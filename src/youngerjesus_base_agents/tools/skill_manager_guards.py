"""015의 이름·출처·경로 규칙을 지키며 모델 요청을 파일별 변경안으로 변환한다."""

import os
from pathlib import Path
import re

from ..agent.prompt_builder import unsafe
from ..agent.skill_utils import SUPPORT, SkillLibrary, parse_skill
from .builtin.files.guards import path_key
from .builtin.files.tool import _directory, _relative
from .registry import InvalidToolArguments


def target_directory(library: SkillLibrary, name: str, create: bool) -> Path:
    if not library.trusted:
        raise PermissionError("신뢰한 프로젝트에서만 스킬을 변경할 수 있습니다")
    if not re.fullmatch(r"[\w-]+", name):
        raise InvalidToolArguments("스킬 이름에 문자, 숫자, 밑줄, 하이픈만 사용하세요")
    if library.ledger:
        state = library.ledger.states().get(name, {})
        if state.get("locked") or state.get("status") == "archived":
            raise PermissionError("잠금 또는 보관 상태입니다")
    entry = library.entries.get(name)
    if create:
        if entry or name in library.project_names:
            raise InvalidToolArguments("이미 존재하는 이름입니다. 기존 스킬을 확인하세요")
        directory = Path("skills") / name
        try:
            # 015는 SKILL.md를 찾은 폴더에서 탐색을 멈춘다.
            with _directory(library.root_fd, directory.parent) as base:
                if "SKILL.md" in os.listdir(base):
                    raise InvalidToolArguments("skills/SKILL.md가 하위 스킬 탐색을 가립니다")
            with _directory(library.root_fd, directory):
                raise InvalidToolArguments("같은 이름의 폴더가 이미 있습니다")
        except FileNotFoundError:
            return directory
    if not entry:
        raise InvalidToolArguments("사용 가능한 스킬을 찾을 수 없습니다")
    if not entry.project or len(entry.directory.parts) < 2:
        raise PermissionError("프로젝트 skills/ 아래의 개별 스킬만 변경할 수 있습니다")
    return entry.directory


def target_file(op: dict) -> Path:
    path = op.get("file_path")
    if path is None:
        return Path("SKILL.md")
    relative = _relative(path)
    if (len(relative.parts) < 2 or relative.parts[0] not in SUPPORT
            or str(relative) != path or "\\" in path or relative.name.casefold() == "skill.md"
            or any(ord(c) < 32 for c in path)):
        raise PermissionError("스킬 보조 폴더의 일반 파일 경로를 지정하세요")
    return relative


def changed_content(op: dict, folder: Path, relative: Path, before: bytes | None) -> bytes | None:
    action = op["action"]
    if action == "create" and before is not None:
        raise InvalidToolArguments("이미 존재하는 스킬입니다")
    if action in ("remove_file", "patch") and before is None:
        raise InvalidToolArguments("대상 파일이 없습니다")
    if action == "remove_file":
        return None
    if "old_string" in op:
        try:
            text = before.decode()
        except UnicodeError as exc:
            raise InvalidToolArguments("부분 수정은 UTF-8 텍스트만 가능합니다") from exc
        old = op["old_string"]
        if not old or text.find(old) < 0 or text.find(old) != text.rfind(old):
            raise InvalidToolArguments("원문이 없거나 여러 곳에 있습니다. 고유한 구간을 지정하세요")
        text = text.replace(old, op["new_string"], 1)
    else:
        text = op["file_content"] if action == "write_file" else op["content"]
    if "\x00" in text or unsafe(text):
        raise InvalidToolArguments("일반 텍스트를 사용하고 지침 우회 문구를 제거하세요")
    if relative == Path("SKILL.md"):
        try:
            skill, _ = parse_skill(text, folder, True)
        except ValueError as exc:
            raise InvalidToolArguments(str(exc)) from exc
        if skill.name != op["name"]:
            raise InvalidToolArguments("헤더의 name과 요청 이름이 다릅니다")
    return text.encode()


def check_alias(paths: dict[str, Path], path: Path) -> None:
    # 대소문자·한글 조합형을 같은 파일로 취급하는 파일 시스템에서도 승인 대상을 하나로 고정한다.
    key = path_key(str(path))
    if paths.setdefault(key, path) != path:
        raise InvalidToolArguments("같은 경로를 서로 다른 표기로 요청했습니다")
