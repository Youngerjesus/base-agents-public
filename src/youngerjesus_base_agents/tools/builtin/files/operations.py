"""열어 둔 폴더 안에서 읽은 버전의 텍스트만 교체한다."""

from dataclasses import dataclass, field
from hashlib import sha256
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from ...registry import InvalidToolArguments
from .tool import _directory, _read, _read_bytes, _relative


def _version(text: str) -> bytes:
    return sha256(text.encode()).digest()


@dataclass
class FileOperations:
    root: int
    excluded: os.stat_result | None
    versions: dict[Path, bytes] = field(default_factory=dict)

    # 연속으로 본 조각의 해시만 들고 있다가 마지막 줄까지 읽은 경우에만 전체 버전으로 인정한다.
    pages: dict[Path, tuple[int, Any]] = field(default_factory=dict)

    def remember_page(self, path: str, start: int, text: str, following: int | None) -> None:
        relative = _relative(path)
        pending = self.pages.pop(relative, None)
        if start == 1:
            digest = sha256()
        elif pending and pending[0] == start:
            digest = pending[1]
        else:
            return
        digest.update(text.encode())
        if following is not None:
            self.pages[relative] = following, digest
        else:
            # 저장 시점에는 디스크 원본 전체의 해시를 다시 대조한다.
            self.versions[relative] = digest.digest()

    def snapshot(self) -> dict[Path, tuple | None]:
        """읽었거나 저장한 파일의 변경만 살핀다. 링크·삭제·접근 불가도 변경으로 구분한다."""
        versions = {}
        for path in self.versions:
            try:
                with _directory(self.root, path.parent) as fd:
                    info = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
                versions[path] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            except OSError:
                versions[path] = None
        return versions

    def read(self, path: str) -> str:
        relative = _relative(path)
        with _directory(self.root, relative.parent) as fd:
            text = _read(fd, relative.name, self.excluded, newline="")
        self.versions[relative] = _version(text)
        return text

    def forget(self, path: str) -> None:
        relative = _relative(path)
        self.pages.pop(relative, None)
        self.versions.pop(relative, None)

    def write(self, path: str, content: str) -> str:
        return self._save(path, content, None)

    def patch(self, path: str, old_string: str, new_string: str) -> str:
        if not old_string:
            raise InvalidToolArguments("교체할 원문이 비었습니다")
        return self._save(path, new_string, old_string)

    def _save(self, path: str, content: str, old: str | None) -> str:
        relative = _relative(path)
        name = relative.name
        if not name or "\0" in content:
            raise InvalidToolArguments("일반 텍스트 파일과 파일명을 지정하세요")
        with _directory(self.root, relative.parent, create=old is None) as fd:
            try:
                original = _read(fd, name, self.excluded, newline="")
            except FileNotFoundError:
                if old is not None or relative in self.versions:
                    raise
                original = None
            if original is not None:
                if "\0" in original:
                    raise ValueError("바이너리 파일은 수정할 수 없습니다")
                if self.versions.get(relative) != _version(original):
                    raise InvalidToolArguments("기존 파일을 다시 읽고 변경 내용을 확인하세요")
                if old is not None:
                    if original.find(old) < 0 or original.find(old) != original.rfind(old):
                        raise InvalidToolArguments("원문이 없거나 여러 곳에 있습니다. 고유한 구간을 지정하세요")
                    content = original.replace(old, content, 1)
            _publish(fd, name, content, original, self.excluded)
            self.versions[relative] = _version(content)
        return f"{path} 저장 완료"


def _publish(fd: int, name: str, content: str, original: str | None, excluded) -> None:
    _publish_bytes(fd, name, content.encode(), original.encode() if original is not None else None, excluded)


def _publish_bytes(fd: int, name: str, content: bytes, original: bytes | None, excluded, *, mode=None) -> None:
    temp = "." + uuid4().hex
    raw = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
    try:
        with os.fdopen(raw, "wb") as out:
            out.write(content)
            if original is not None:
                mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            if mode is not None:
                os.fchmod(raw, mode & 0o777)
        if original is None:
            # 새 파일을 쓰는 사이 다른 주체가 같은 경로를 만들었으면 교체하지 않는다.
            os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
        else:
            if _read_bytes(fd, name, excluded) != original:
                raise InvalidToolArguments("파일이 바뀌었습니다. 다시 읽으세요")
            os.replace(temp, name, src_dir_fd=fd, dst_dir_fd=fd)
            return
    finally:
        try:
            os.unlink(temp, dir_fd=fd)
        except FileNotFoundError:
            pass
