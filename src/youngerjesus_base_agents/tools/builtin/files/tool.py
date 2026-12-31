"""001의 로컬 읽기와 002의 지정 폴더 전용 읽기·검색 도구."""

from contextlib import contextmanager
from contextvars import ContextVar
from fnmatch import fnmatchcase
from functools import partial
from itertools import islice
import json
import os
from pathlib import Path
import stat

from ...registry import InvalidToolArguments, ToolRegistry


# 셀 안의 연속 읽기와 편집 근거는 모델의 직접 호출과 분리한다.
cell_files = ContextVar("cell_files", default=None)


def read_file_tool(path: Path) -> str:
    """001의 신뢰하는 로컬 대역이 지정한 UTF-8 파일 전체를 읽는다."""
    return path.read_text(encoding="utf-8")


def _relative(path: str) -> Path:
    relative = Path(path)
    if (not path or relative.is_absolute() or "\x00" in path
            or any(part.startswith(".") for part in relative.parts)):
        raise ValueError("허용되지 않은 경로")
    return relative


@contextmanager
def _directory(root_fd: int, path: Path, *, create: bool = False, created: list[Path] | None = None):
    # 각 단계를 열린 폴더 기준으로 열어 중간 링크도 따라가지 않는다.
    fd = os.dup(root_fd)
    try:
        for i, part in enumerate(path.parts):
            if create:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                    if created is not None:
                        created.append(Path(*path.parts[:i + 1]))
                except FileExistsError:
                    pass
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _readable(info: os.stat_result, excluded: os.stat_result | None) -> bool:
    # 진행 중인 추적 파일은 이름이 바뀌어도 읽기·검색에서 제외한다.
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and (excluded is None or not os.path.samestat(info, excluded)))


@contextmanager
def _open_read(fd: int, name: str, excluded: os.stat_result | None):
    if not _readable(os.stat(name, dir_fd=fd, follow_symlinks=False), excluded):
        raise ValueError("링크 없는 일반 파일만 읽을 수 있으며 실행 중인 추적 파일은 제외합니다")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    file_fd = os.open(name, flags, dir_fd=fd)
    try:
        info = os.fstat(file_fd)
        if not _readable(info, excluded):
            raise ValueError("링크 없는 일반 파일만 읽을 수 있으며 실행 중인 추적 파일은 제외합니다")
        yield file_fd
    finally:
        os.close(file_fd)


def _read_bytes(fd: int, name: str, excluded: os.stat_result | None) -> bytes:
    with _open_read(fd, name, excluded) as raw, open(raw, "rb", closefd=False) as stream:
        return stream.read()


def _read(fd: int, name: str, excluded: os.stat_result | None, *, newline=None) -> str:
    with _open_read(fd, name, excluded) as raw, open(raw, encoding="utf-8", newline=newline, closefd=False) as stream:
        return stream.read()


def workspace_read(root_fd: int, path: str, *, excluded: os.stat_result | None = None) -> str:
    relative = _relative(path)
    with _directory(root_fd, relative.parent) as fd:
        return _read(fd, relative.name, excluded)


def _read_page(root_fd, excluded, path, offset, limit, files):
    relative = _relative(path)
    if any(n is not None and (type(n) is not int or n < 1) for n in (offset, limit)):
        raise InvalidToolArguments("시작 줄과 줄 수는 양의 정수입니다")
    start = offset or 1
    with _directory(root_fd, relative.parent) as folder, _open_read(folder, relative.name, excluded) as raw:
        with open(raw, encoding="utf-8", newline="", closefd=False) as stream:
            try:
                lines = list(islice(stream, start - 1, None if limit is None else start - 1 + limit))
            except UnicodeDecodeError:
                raise
            except ValueError as exc:
                raise InvalidToolArguments("줄 위치가 범위를 벗어났습니다") from exc
            following = start + len(lines) if stream.read(1) else None
    text = "".join(lines)
    if files:
        files.remember_page(path, start, text, following)
    return json.dumps(dict(offset=start, text=text, next_offset=following), ensure_ascii=False)


def _raise_error(error: OSError) -> None:
    raise error


def search_tool(root_fd: int, pattern: str, target: str, path: str, *,
                excluded: os.stat_result | None = None) -> str:
    """이름은 glob, 내용은 리터럴로 대조하고 경로만 돌려준다."""
    if not pattern:
        raise InvalidToolArguments("빈 검색어")
    base = _relative(path)
    matches = []
    with _directory(root_fd, base) as fd:
        for directory, dirs, files, current in os.fwalk(".", dir_fd=fd, onerror=_raise_error):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in files:
                if name.startswith("."):
                    continue
                info = os.stat(name, dir_fd=current, follow_symlinks=False)
                if not _readable(info, excluded):
                    continue
                relative = (base / directory / name).as_posix()
                if target == "files":
                    found = fnmatchcase(name, pattern) or fnmatchcase(relative, pattern)
                else:
                    try:
                        found = pattern in _read(current, name, excluded)
                    except UnicodeDecodeError:
                        continue
                if found:
                    matches.append(relative)
    return json.dumps(sorted(matches), ensure_ascii=False)


@contextmanager
def file_tools(root: Path, *, writable: bool = False, gate=None, excluded: os.stat_result | None = None):
    """실행 중 사용자 지정 폴더를 고정하고 마지막에 닫는다."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if writable and gate is None:
            from ....approval.gate import ApprovalGate, Policy
            gate = ApprovalGate(root, Policy.default())
        registry = ToolRegistry(gate=gate, workspace_fd=fd)
        reader = partial(workspace_read, fd, excluded=excluded)
        if writable:
            from .operations import FileOperations

            files = FileOperations(fd, excluded)
            registry.files = files
            reader = files.read
            text = {"type": "string"}
            registry.register_builtin("write_file", "새 하위 폴더와 UTF-8 파일을 만들거나 전체를 교체한다. "
                              "기존 파일은 먼저 읽어야 한다. 저장은 즉시 적용된다.",
                              {"path": text, "content": text},
                              lambda path, content: (cell_files.get() or files).write(path, content))
            registry.register_builtin("patch", "먼저 읽은 파일에서 정확히 한 곳의 원문을 교체한다. 나머지는 유지한다.",
                              {"path": text, "old_string": text, "new_string": text},
                              lambda **args: (cell_files.get() or files).patch(**args))
        def read_file(path, offset=None, limit=None):
            if offset is None and limit is None:
                return reader(path)
            if registry.limits:
                limit = min(limit or registry.limits.max_lines, registry.limits.max_lines)
            return _read_page(fd, excluded, path, offset, limit, cell_files.get() or registry.files)

        registry.register_builtin(
            "read_file", "UTF-8 파일을 읽는다. 전체 읽기는 offset, limit을 null로 둔다. "
            "부분 읽기는 1부터 시작하는 줄 번호 offset, 줄 수 limit과 다음 줄 next_offset을 사용한다.",
            {"path": {"type": "string", "description": "파일의 상대 경로"},
             "offset": {"type": ["integer", "null"], "minimum": 1},
             "limit": {"type": ["integer", "null"], "minimum": 1}},
            read_file,
        )
        registry.register_builtin(
            "search_files", "조건에 맞는 파일의 상대 경로 목록만 반환한다.",
            {
                "pattern": {"type": "string", "description": "내용은 일반 문자열, 파일명은 glob 패턴"},
                "target": {"type": "string", "enum": ["content", "files"],
                           "description": "content는 내용 검색, files는 파일명 검색"},
                "path": {"type": "string", "description": "검색 시작 폴더의 상대 경로. 루트는 ."},
            },
            partial(search_tool, fd, excluded=excluded),
        )
        yield registry
    finally:
        os.close(fd)
