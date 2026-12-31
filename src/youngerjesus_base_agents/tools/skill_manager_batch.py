"""변경 전에 묶음 전체를 계산한다. 승인한 내용만 반영하고 실패하면 역순으로 복구한다."""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path

from ..agent.skill_utils import SkillLibrary
from ..agent.turn_observer_lifecycle import current_turn
from .builtin.files.guards import file_diff, file_snapshot, path_key
from .builtin.files.operations import _publish_bytes
from .builtin.files.tool import _directory, _raise_error, _read_bytes, _relative
from .registry import InvalidToolArguments
from .skill_manager_guards import changed_content, check_alias, target_directory, target_file


class SkillWriteError(Exception):
    """파일 반영 실패 후 기존 상태 복구까지 확인한 경우에만 사용한다."""


def _event(status, **fields):
    if observer := current_turn.get():
        observer.tool_event("SkillBatch", status=status, **fields)


@dataclass
class Change:
    index: int
    before: bytes | None
    after: bytes | None
    mode: int | None

    def preview(self, path):
        label = "생성" if self.before is None else "삭제" if self.after is None else "수정"
        before, after = self.before or b"", self.after or b""
        try:
            diff = file_diff(path, before.decode(), after.decode())
        except UnicodeDecodeError:
            diff = f"{path} · 원본 바이너리 {len(before)} 바이트"
            if self.after is not None:
                diff += "\n" + file_diff(path, "", after.decode(errors="replace"))
        return f"{label} · {path}\n{diff}"


@dataclass
class Batch:
    library: SkillLibrary = field(compare=False)
    operations: list[dict]
    files: dict[Path, Change] = field(default_factory=dict)
    directories: dict[Path, int] = field(default_factory=dict)
    snapshots: dict[Path, tuple] = field(default_factory=dict)

    actor: str = field(default="agent", compare=False)
    reason: str = field(default="skill_manage", compare=False)
    evidence: list = field(default_factory=list, compare=False)

    @property
    def paths(self):
        return {path_key(str(p)) for p in self.files}

    def preview(self):
        details = [change.preview(path) for path, change in self.files.items()]
        details.extend(f"폴더 삭제 · {p}" for p in self.directories)
        return "\n".join(details)

    def capture(self, path, index):
        if path not in self.files:
            self.snapshots[path] = file_snapshot(self.library.root, str(path))
            try:
                with _directory(self.library.root_fd, path.parent) as fd:
                    raw = _read_bytes(fd, path.name, self.library.excluded)
                    mode = os.stat(path.name, dir_fd=fd, follow_symlinks=False).st_mode & 0o777
            except FileNotFoundError:
                raw = mode = None
            self.files[path] = Change(index, raw, raw, mode)
        return self.files[path]

    def delete_tree(self, folder):
        # 열람할 수 있는 항목만 삭제안에 넣는다. 모르는 파일을 재귀 삭제하지 않는다.
        with _directory(self.library.root_fd, folder) as base:
            for current, dirs, files, fd in os.fwalk(".", dir_fd=base, onerror=_raise_error):
                parent = folder / current
                self.directories[parent] = os.fstat(fd).st_mode & 0o777
                self.snapshots[parent] = file_snapshot(self.library.root, str(parent))
                for name in dirs + files:
                    _relative(name)
                for name in dirs:
                    with _directory(fd, Path(name)):
                        pass
                for name in sorted(files):
                    self.capture(parent / name, 0).after = None


def prepare(library: SkillLibrary, operations: list[dict]) -> Batch:
    if not operations or (len(operations) > 1 and any(op["action"] == "delete" for op in operations)):
        raise InvalidToolArguments("작업을 한 개 이상 지정하고 delete는 단독으로 요청하세요")
    if not os.path.samestat(os.fstat(library.root_fd), library.root.lstat()):
        raise PermissionError("작업 폴더가 바뀌었습니다")
    library.refresh()
    batch = Batch(library, operations)
    targets, aliases = {}, {}
    for i, op in enumerate(operations):
        name, action = op["name"], op["action"]
        try:
            if action == "create" and name in targets:
                raise InvalidToolArguments("create는 스킬마다 맨 앞에서 한 번만 가능합니다")
            if name not in targets:
                folder = target_directory(library, name, action == "create")
                check_alias(aliases, folder)
                targets[name] = folder
                main = folder / "SKILL.md"
                batch.snapshots[main] = file_snapshot(library.root, str(main))
            folder = targets[name]
            if action == "delete":
                batch.delete_tree(folder)
                continue
            relative = target_file(op)
            path = folder / relative
            check_alias(aliases, path)
            if path in batch.files and "old_string" not in op:
                raise InvalidToolArguments("같은 파일을 다시 덮어쓰지 말고 변경안을 합치세요")
            change = batch.capture(path, i)
            change.after = changed_content(op, folder, relative, change.after)
            change.index = i
        except InvalidToolArguments as exc:
            _event("invalid", failed_index=i)
            raise InvalidToolArguments(f"operations[{i}] · {exc}") from exc
    return batch


def _write(library, path, before, after, mode, created):
    with _directory(library.root_fd, path.parent, create=before is None, created=created) as fd:
        if after is None:
            if _read_bytes(fd, path.name, library.excluded) != before:
                raise InvalidToolArguments("삭제 대상이 변경됐습니다")
            os.unlink(path.name, dir_fd=fd)
        else:
            _publish_bytes(fd, path.name, after, before, library.excluded, mode=mode)


def _rmdir(library, path):
    with _directory(library.root_fd, path.parent) as fd:
        os.rmdir(path.name, dir_fd=fd)


def _restore(batch, applied, created, removed):
    library = batch.library
    errors = []
    for path in reversed(removed):
        try:
            with _directory(library.root_fd, path.parent) as fd:
                os.mkdir(path.name, dir_fd=fd)
                os.chmod(path.name, batch.directories[path], dir_fd=fd)
        except OSError:
            errors.append(path)
    for path in reversed(applied):
        change = batch.files[path]
        try:
            _write(library, path, change.after, change.before, change.mode, None)
        except (OSError, ValueError, InvalidToolArguments):
            errors.append(path)
    for path in reversed(created):
        try:
            _rmdir(library, path)
        except OSError:
            errors.append(path)
    return errors


def apply_batch(batch: Batch) -> str:
    library = batch.library
    snapshots = library.ledger.snapshot(batch) if library.ledger else None
    applied, created, removed = [], [], []
    index = 0
    try:
        for path, change in batch.files.items():
            index = change.index
            if change.before != change.after:
                _write(library, path, change.before, change.after, change.mode, created)
                applied.append(path)
        for path in reversed(batch.directories):
            _rmdir(library, path)
            removed.append(path)
        library.refresh()
        if library.ledger:
            library.ledger.record(batch, snapshots)
    except BaseException as exc:
        errors = _restore(batch, applied, created, removed)
        library.refresh()
        _event("rollback_failed" if errors else "rolled_back", failed_index=index, applied=len(applied))
        if errors:
            raise ValueError("스킬 복구 실패 · 직접 확인할 경로 " + ", ".join(map(str, errors))) from exc
        if isinstance(exc, (OSError, InvalidToolArguments)):
            raise SkillWriteError(
                f"operations[{index}] 반영 실패 ({type(exc).__name__}) · 기존 상태 복구 완료. "
                "작업 폴더의 권한과 변경 상태를 확인하세요.") from exc
        raise
    results = [{"action": op["action"], "name": op["name"]} for op in batch.operations]
    _event("applied", applied=len(applied), operations=results)
    return json.dumps(dict(success=True, operations_applied=len(results), results=results), ensure_ascii=False)
