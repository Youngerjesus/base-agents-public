"""프로필과 신뢰한 작업 폴더에서 목록을 만들고 선택한 스킬만 모델에 제공한다."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import re

import yaml

from ..tools.builtin.files.tool import _directory, _read, _readable, _relative, workspace_read
from .prompt_builder import unsafe
from .skill_preprocessing import preprocess_skill_content

SUPPORT = {"references", "scripts", "templates", "assets"}


def strings(values) -> bool:
    return isinstance(values, list) and all(isinstance(v, str) and v.strip() for v in values)


def trusted_project(root: Path, directories: list[str]) -> bool:
    if not strings(directories) or any(not Path(d).expanduser().is_absolute() for d in directories):
        raise ValueError("skills.trusted_project_dirs에는 절대 경로 목록을 지정하세요")
    return root in {Path(d).expanduser().resolve() for d in directories}


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    directory: Path
    project: bool
    requires: tuple[str, ...]

    @property
    def label(self):
        return ("프로젝트/" if self.project else "프로필/") + self.directory.as_posix()


def parse_skill(text: str, directory: Path, project: bool) -> tuple[Skill, str]:
    head, separator, rest = text.removeprefix("\ufeff").partition("\n")
    header, end, body = rest.partition("\n---\n")
    if head.strip() != "---" or not separator or not end or not body.strip():
        raise ValueError("YAML 헤더와 본문이 필요합니다")
    try:
        data = yaml.safe_load(header)
    except yaml.YAMLError as exc:
        raise ValueError("잘못된 YAML") from exc
    if not isinstance(data, dict):
        raise ValueError("잘못된 스킬 헤더")
    name, desc = data.get("name"), data.get("description")
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name):
        raise ValueError("이름에 문자, 숫자, 밑줄, 하이픈만 사용하세요")
    if not isinstance(desc, str) or not desc.strip() or unsafe(text):
        raise ValueError("설명 누락 또는 위험 지시")
    metadata = data.get("metadata", {})
    hermes = metadata.get("hermes", {}) if isinstance(metadata, dict) else None
    if not isinstance(hermes, dict):
        raise ValueError("잘못된 metadata.hermes")
    requires = hermes.get("requires_tools", data.get("requires_tools", []))
    if not strings(requires):
        raise ValueError("requires_tools는 도구 이름 목록이어야 합니다")
    return Skill(name, " ".join(desc.split()), directory, project, tuple(requires)), body.strip()


@dataclass
class SkillLibrary:
    home: Path
    root_fd: int
    root: Path
    excluded: os.stat_result | None
    tools: set[str]
    trusted_project_dirs: list[str] = field(default_factory=list)
    disabled: list[str] = field(default_factory=list)
    auto_load: list[str] = field(default_factory=list)
    trusted: bool = field(default=False, init=False)
    entries: dict[str, Skill] = field(default_factory=dict, init=False)
    project_names: set[str] = field(default_factory=set, init=False)
    problems: list[str] = field(default_factory=list, init=False)
    ledger: object = field(default=None, init=False, repr=False)
    requested: str = field(default="", init=False)
    invocation: str = field(default="", init=False)

    def __post_init__(self):
        if not strings(self.disabled) or not strings(self.auto_load):
            raise ValueError("skills 설정에는 문자열 목록을 사용하세요")
        self.trusted = trusted_project(self.root, self.trusted_project_dirs)
        self.auto_load = list(dict.fromkeys(self.auto_load))

    @contextmanager
    def base(self, project):
        if project:
            if not self.trusted:
                raise PermissionError("신뢰하지 않은 프로젝트")
            yield self.root_fd
        else:
            fd = os.open(self.home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                yield fd
            finally:
                os.close(fd)

    def _scan(self, project: bool):
        found = {}
        try:
            with self.base(project) as root, _directory(root, Path("skills")) as fd:
                for folder, dirs, files, current in os.fwalk(".", dir_fd=fd):
                    dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                    if "SKILL.md" not in files:
                        continue
                    dirs.clear()  # 스킬 안의 보조 문서를 새 스킬로 등록하지 않는다.
                    directory = Path("skills") / folder
                    try:
                        skill, _ = parse_skill(_read(current, "SKILL.md", self.excluded), directory, project)
                    except (ValueError, OSError) as exc:
                        reason = str(exc) if type(exc) is ValueError else "읽기 차단"
                        self.problems.append(f"{directory} · {reason}")
                        continue
                    if skill.name in found:
                        self.problems.append(f"{skill.name} · 같은 출처에 이름 중복")
                        found[skill.name] = None
                    else:
                        found[skill.name] = skill
        except FileNotFoundError:
            pass
        except OSError:
            self.problems.append(("프로젝트" if project else "프로필") + " · skills 폴더 접근 차단")
        return found

    def refresh(self):
        self.problems.clear()
        found = self._scan(False)
        if self.trusted:
            local = self._scan(True)
            self.project_names = set(local)
            if self.ledger:
                for name, state in self.ledger.states().items():
                    if state["status"] == "archived" and name in local:
                        local[name] = None
            found.update(local)
        self.entries = {name: skill for name, skill in sorted(found.items())
                        if skill and name not in self.disabled and self.tools.issuperset(skill.requires)}

    @property
    def index(self) -> dict[str, str]:
        return {name: item.description for name, item in self.entries.items()}

    def _linked_files(self, folder: int):
        groups = {}
        for parent, dirs, files, fd in os.fwalk(".", dir_fd=folder):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and (parent != "." or d in SUPPORT))
            if parent == ".":
                continue
            for name in sorted(files):
                if name.startswith(".") or not _readable(os.stat(name, dir_fd=fd, follow_symlinks=False),
                                                         self.excluded):
                    continue
                path = Path(parent) / name
                groups.setdefault(path.parts[0], []).append(path.as_posix())
        return groups

    def view(self, name: str, file_path: str | None = None) -> dict:
        skill = self.entries.get(name)
        if not skill:
            raise FileNotFoundError("사용할 수 없는 스킬입니다")
        with self.base(skill.project) as root, _directory(root, skill.directory) as fd:
            current, body = parse_skill(_read(fd, "SKILL.md", self.excluded), skill.directory, skill.project)
            if current != skill:
                raise ValueError("스킬 정보가 변경됐습니다. 목록을 다시 확인하세요")
            linked = self._linked_files(fd)
            if file_path is not None:
                path = _relative(file_path)
                if not path.parts or path.parts[0] not in SUPPORT:
                    raise ValueError("스킬의 보조 폴더 안에서만 읽을 수 있습니다")
                if file_path not in linked.get(path.parts[0], []):
                    raise FileNotFoundError("스킬 보조 파일을 찾을 수 없습니다")
                try:
                    content = workspace_read(fd, file_path, excluded=self.excluded)
                except UnicodeDecodeError:
                    return dict(success=True, name=name, file=file_path, is_binary=True,
                                content="바이너리 파일 · 텍스트 없음")
                return dict(success=True, name=name, file=file_path, content=content, file_type=path.suffix)
            directory = str(skill.directory) if skill.project else None
            return dict(success=True, name=name, description=skill.description, source=skill.label,
                        skill_dir=directory, content=preprocess_skill_content(body, directory),
                        linked_files=linked)

    def read_key(self, args: dict) -> str | None:
        from ..tools.builtin.files.guards import path_key
        item = self.entries.get(args["name"])
        if not item:
            return None
        relative = _relative(args["file_path"] or "SKILL.md")
        path = path_key(str(item.directory / relative))
        return path if item.project else "profile:" + path

    def snapshot(self, tool: str, args: dict) -> tuple:
        """013이 사용자 응답을 기다리는 동안 파일이나 탐색 대상이 바뀌었는지 비교한다."""
        from ..tools.builtin.files.guards import file_snapshot
        if tool == "skills_list":
            self.refresh()
            return tuple(self.entries.items())
        item = self.entries.get(args["name"])
        if not item:
            return ()
        base = self.root if item.project else self.home
        path = item.directory / _relative(args["file_path"] or "SKILL.md")
        return (file_snapshot(base, str(item.directory / "SKILL.md")), file_snapshot(base, str(path)))
