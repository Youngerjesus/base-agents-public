"""프로필의 두 기억 파일을 관리한다. 프롬프트 사본은 세션이 별도로 보관한다."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import stat
import unicodedata
from uuid import uuid4

from ..agent.prompt_builder import unsafe
from ..approval.detection.secrets import safe_text
from .builtin.files.tool import _directory, _read

FILES = {"memory": "MEMORY.md", "user": "USER.md"}
DELIMITER = "\n§\n"


class MemoryWriteError(ValueError):
    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


class MemoryConflict(MemoryWriteError):
    pass


def _blocked(text):
    return (
        unsafe(text)
        or not safe_text(text)
        or any(unicodedata.category(c) in {"Cc", "Cs"} and c not in "\t\n" for c in text)
    )


def _visible(entries):
    return ["[BLOCKED · 위험 항목]" if _blocked(e) else e for e in entries]


def _validate(entry):
    if not entry.strip() or "§" in entry.splitlines() or _blocked(entry):
        raise MemoryWriteError("빈 내용, 항목 구분자, 위험한 지시 또는 비밀은 저장할 수 없습니다")


@contextmanager
def _locked(home, filename):
    import fcntl

    # 디렉터리를 고정하고 별도 잠금 파일을 사용한다. 본문 파일은 저장 때 교체된다.
    root = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with _directory(root, Path("memories"), create=True) as fd:
            # 처음 두 세션이 동시에 진입해도 잠금 파일의 생성자는 하나다.
            flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
            try:
                lock = os.open(filename + ".lock", flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
            except FileExistsError:
                lock = os.open(filename + ".lock", flags, dir_fd=fd)
            try:
                info = os.fstat(lock)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
                    raise PermissionError("기억 잠금 파일을 확인하세요")
                fcntl.flock(lock, fcntl.LOCK_EX)
                yield fd
            finally:
                os.close(lock)
    finally:
        os.close(root)


def _write(fd, filename, content):
    temp = ".mem_" + uuid4().hex
    raw = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
    try:
        with os.fdopen(raw, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, filename, src_dir_fd=fd, dst_dir_fd=fd)
    except BaseException:
        os.unlink(temp, dir_fd=fd)
        raise


@dataclass(frozen=True)
class MemorySettings:
    memory_enabled: bool
    user_profile_enabled: bool
    memory_char_limit: int
    user_char_limit: int
    write_approval: bool
    max_consolidation_failures: int

    def __post_init__(self):
        flags = self.memory_enabled, self.user_profile_enabled, self.write_approval
        limits = self.memory_char_limit, self.user_char_limit, self.max_consolidation_failures
        if any(type(f) is not bool for f in flags) or any(type(n) is not int or n < 1 for n in limits):
            raise ValueError("memory 설정은 활성화 여부와 양의 정수 한도를 확인하세요")

    @property
    def limits(self):
        limits = {}
        if self.memory_enabled:
            limits["memory"] = self.memory_char_limit
        if self.user_profile_enabled:
            limits["user"] = self.user_char_limit
        return limits


@dataclass
class MemoryStore:
    home: Path
    settings: MemorySettings
    failures: int = 0

    @staticmethod
    def _read_entries(fd, name):
        try:
            text = _read(fd, name, None)
        except FileNotFoundError:
            return []
        return list(dict.fromkeys(item.strip() for item in text.split(DELIMITER) if item.strip()))

    def load_from_disk(self):
        """읽을 때에만 스냅샷을 만든다. 위험 항목과 수동 편집에 의한 초과분을 지우지 않는다."""
        blocks = []
        for target, limit in self.settings.limits.items():
            name = FILES[target]
            with _locked(self.home, name) as fd:
                entries = self._read_entries(fd, name)
            if entries:
                used = len(DELIMITER.join(entries))
                warning = " · 한도 초과" if used > limit else ""
                blocks.append(
                    f"## 프로필 {name} [{used}/{limit}자{warning}]\n" + DELIMITER.join(_visible(entries))
                )
        return "\n\n".join(blocks)

    def _retry(self, message, original, limit, **details):
        self.failures += 1
        if self.failures > self.settings.max_consolidation_failures:
            raise MemoryWriteError("이번 턴의 기억 정리 재시도를 중지하고 사용자에게 답하세요.", done=True)
        raise MemoryWriteError(
            message,
            current_entries=_visible(original),
            used=len(DELIMITER.join(original)),
            limit=limit,
            **details,
        )

    def _change(self, working, op, expected, original, limit):
        action = op["action"]
        content = op.get("content", "")
        if action == "add":
            entry = content.strip()
            _validate(entry)
            if entry not in working:
                working.append(entry)
            return None
        old = op["old_text"]
        if not old.strip() or action not in {"remove", "patch"}:
            raise MemoryWriteError("기존 항목을 식별할 old_text가 필요합니다")
        if expected is not None:
            if expected not in working or old not in expected:
                raise MemoryConflict("승인 대기 중 기억 원본이 변경됐습니다")
            entry = expected
        else:
            matches = [old] if old in working else [e for e in working if old in e]
            if not matches:
                self._retry("일치하는 기억이 없습니다. 현재 항목을 확인하세요.", original, limit)
            if len(matches) > 1:
                raise MemoryWriteError("여러 항목이 일치합니다. old_text를 더 구체적으로 지정하세요")
            entry = matches[0]
        if action == "remove":
            working.remove(entry)
        else:
            if entry.find(old) != entry.rfind(old) or not content.strip() or content == old:
                raise MemoryWriteError("한 번만 나타나는 구간과 변경할 새 내용이 필요합니다")
            patched = entry.replace(old, content, 1).strip()
            _validate(patched)
            working[working.index(entry)] = patched
        return entry

    def apply_batch(self, target, operations, *, preview=False, matched=None):
        """승인 대기 중에는 잠금을 놓고, 적용 시 검토한 항목만 다시 찾아 바꾼다."""
        if target not in self.settings.limits or not operations:
            raise MemoryWriteError("활성화된 기억 대상과 한 개 이상의 변경이 필요합니다")
        name, limit = FILES[target], self.settings.limits[target]
        try:
            with _locked(self.home, name) as fd:
                return self._apply_locked(fd, name, target, operations, limit, preview, matched)
        except MemoryWriteError:
            raise
        except (OSError, ValueError) as error:
            raise MemoryWriteError(
                "기억 파일 접근 또는 저장에 실패했습니다. 파일과 권한을 확인하세요."
            ) from error

    def _apply_locked(self, fd, name, target, operations, limit, preview, matched):
        original = self._read_entries(fd, name)
        working = original.copy()
        pins = []
        for i, op in enumerate(operations):
            expected = matched[i] if matched is not None else None
            pins.append(self._change(working, op, expected, original, limit))
        working = list(dict.fromkeys(working))
        if original and not working and len(operations) != 1:
            raise MemoryWriteError("기억을 일괄 삭제할 수 없습니다. 마지막 항목은 단독으로 삭제하세요")
        text = DELIMITER.join(working)
        if len(text) > limit and not set(working).issubset(original):
            self._retry(
                f"한도보다 {len(text) - limit}자 초과. 기존 정보를 보존하며 patch로 줄이고 "
                "새 항목을 함께 넣어 한 묶음으로 다시 요청하세요.",
                original,
                limit,
                over_by=len(text) - limit,
            )
        if preview:
            return pins
        if working != original:
            _write(fd, name, text)
        self.failures = 0
        return dict(
            success=True,
            done=True,
            target=target,
            used=len(text),
            limit=limit,
            entry_count=len(working),
            changed=working != original,
        )
