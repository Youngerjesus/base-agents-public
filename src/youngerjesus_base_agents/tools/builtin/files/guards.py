"""파일 도구와 셸의 지침 파일 보호에 같은 파일명을 적용한다."""

from difflib import unified_diff
import json
import os
from pathlib import Path
import unicodedata

from .tool import _directory, _read, _relative


def path_key(path: str) -> str:
    return unicodedata.normalize("NFD", str(_relative(path))).casefold()


def protected(path, names):
    return Path(path_key(path)).name in {name.casefold() for name in names}


def file_snapshot(root: Path, path: str) -> tuple:
    """승인할 파일과 상위 폴더의 동일성을 확인한다. 없는 폴더는 만들지 않는다."""
    relative = _relative(path)
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        base = os.fstat(root_fd)
        identity = (base.st_dev, base.st_ino)
        try:
            with _directory(root_fd, relative.parent) as fd:
                parent = os.fstat(fd)
                identity += (parent.st_dev, parent.st_ino)
                info = os.stat(relative.name, dir_fd=fd, follow_symlinks=False)
                return identity + (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        except FileNotFoundError:
            return identity
    finally:
        os.close(root_fd)


def preview(root: Path, name: str, args: dict) -> str:
    relative = _relative(args["path"])
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            with _directory(root_fd, relative.parent) as fd:
                before = _read(fd, relative.name, None, newline="")
        except FileNotFoundError:
            if name == "patch":
                raise
            before = ""
    finally:
        os.close(root_fd)
    if name == "patch":
        old = args["old_string"]
        if not old or before.find(old) < 0 or before.find(old) != before.rfind(old):
            from ...registry import InvalidToolArguments
            raise InvalidToolArguments("고유한 교체 구간을 지정하세요")
        after = before.replace(old, args["new_string"], 1)
    else:
        after = args["content"]
    return file_diff(relative, before, after)


def file_diff(relative: Path, before: str, after: str) -> str:
    path = json.dumps(str(relative), ensure_ascii=False)
    lines = unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                         fromfile=path, tofile=path)
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                   for line in lines) or f"{path} · 내용 차이 없음"
