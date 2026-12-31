"""승인된 스킬 패키지의 이력. 대화 저장소의 작업 폴더별 공간을 사용한다."""

import base64
import json
import os
from pathlib import Path
import time

from ..agent.trajectory import fingerprint
from ..approval.prompt import Answer, Request
from .builtin.files.guards import path_key
from .builtin.files.tool import _directory, _read_bytes, _relative, _raise_error


def package(lib, folder):
    files = {}
    try:
        with _directory(lib.root_fd, folder) as root:
            for current, dirs, names, fd in os.fwalk(".", dir_fd=root, onerror=_raise_error):
                for child in dirs:
                    with _directory(fd, _relative(child)):
                        pass
                for name in names:
                    path = Path(current) / _relative(name)
                    raw = _read_bytes(fd, name, lib.excluded)
                    mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode & 0o777
                    files[str(path)] = [base64.b64encode(raw).decode(), mode]
    except FileNotFoundError:
        if (lib.root / folder).exists():
            raise
        return {}
    return files


class SkillLedger:
    def __init__(self, db, lib):
        self.db, self.lib, self.workspace = db, lib, str(lib.root)
        db.executescript("""
        CREATE TABLE IF NOT EXISTS skill_log(
            workspace TEXT, name TEXT, version INTEGER, payload TEXT,
            PRIMARY KEY(workspace,name,version));
        CREATE TABLE IF NOT EXISTS skill_state(workspace TEXT,name TEXT,payload TEXT,
            PRIMARY KEY(workspace,name));
        CREATE TABLE IF NOT EXISTS curator_runs(workspace TEXT PRIMARY KEY, last REAL, suggestion TEXT);
        """)

    def states(self):
        rows = self.db.execute("SELECT name,payload FROM skill_state WHERE workspace=?", (self.workspace,))
        return {name: json.loads(data) for name, data in rows}

    def set_state(self, name, **fields):
        current = self.states().get(name, {})
        self.db.execute(
            "INSERT OR REPLACE INTO skill_state VALUES(?,?,?)",
            (self.workspace, name, json.dumps(current | fields)),
        )

    def protected(self, path):
        key = path_key(path)
        return any(
            (state.get("locked") or state.get("status") == "archived")
            and (key == path_key(state["folder"]) or key.startswith(path_key(state["folder"]) + "/"))
            for state in self.states().values()
        )

    def history(self, name):
        return [
            json.loads(r[0])
            for r in self.db.execute(
                "SELECT payload FROM skill_log WHERE workspace=? AND name=? ORDER BY version",
                (self.workspace, name),
            )
        ]

    def snapshot(self, batch):
        result = {}
        for op in batch.operations:
            name = op["name"]
            if name in result:
                continue
            entry = self.lib.entries.get(name)
            folder = entry.directory if entry else Path("skills") / name
            if self.protected(str(folder)):
                raise PermissionError("잠금 또는 보관 상태입니다")
            result[name] = folder, package(self.lib, folder)
        return result

    def record(self, batch, snapshots):
        # 승인 대기 제안의 삭제와 동일한 트랜잭션을 사용한다.
        self.db.execute("SAVEPOINT skill_change")
        try:
            for name, (folder, before) in snapshots.items():
                after = package(self.lib, folder)
                if before == after:
                    continue
                history = self.history(name)
                now = time.time()
                row = dict(
                    version=len(history) + 1,
                    folder=str(folder),
                    at=now,
                    actor=batch.actor,
                    reason=batch.reason,
                    evidence=batch.evidence,
                    before=before,
                    after=after,
                    digest=fingerprint(after),
                    actions=[op["action"] for op in batch.operations if op["name"] == name],
                )
                self.db.execute(
                    "INSERT INTO skill_log VALUES(?,?,?,?)",
                    (self.workspace, name, row["version"], json.dumps(row)),
                )
                state = self.states().get(name, {})
                owned = (not before and "create" in row["actions"]) or state.get("agent", False)
                self.set_state(
                    name,
                    status="active" if after else "deleted",
                    agent=owned,
                    activity=now,
                    folder=str(folder),
                )
        except BaseException:
            self.db.execute("ROLLBACK TO skill_change")
            raise
        finally:
            self.db.execute("RELEASE skill_change")

    def rollback(self, gate, name, version):
        from .skill_manager_batch import Batch, apply_batch

        history = self.history(name)
        if not history or not 0 <= version < len(history):
            raise ValueError("현재보다 이전 버전을 지정하세요")
        latest = history[-1]
        target = history[version - 1]["after"] if version else history[0]["before"]
        folder = _relative(latest["folder"])
        if not target or any(r["folder"] != str(folder) for r in history[version:]):
            raise ValueError("복원할 수 있는 패키지 버전이 아닙니다")
        if self.protected(str(folder)) or gate.policy.tools.get("skill_manage") == "deny":
            raise PermissionError("잠금 또는 정책 차단")
        batch = Batch(
            self.lib,
            [dict(name=name, action="rollback")],
            actor="user",
            reason=f"v{version} 복구",
            evidence=[latest["digest"]],
        )
        for path in sorted(target.keys() | latest["after"].keys()):
            change = batch.capture(folder / _relative(path), 0)
            if path in target:
                encoded, mode = target[path]
                change.after = base64.b64decode(encoded, validate=True)
                if change.mode is None:
                    change.mode = mode
            else:
                change.after = None

        def check():
            if (
                package(self.lib, folder) != latest["after"]
                or self.history(name)[-1] != latest
                or self.protected(str(folder))
            ):
                raise ValueError("수동 변경 또는 잠금 충돌 · 복구 중단")

        check()
        if (
            gate._ask(
                Request(
                    "skill_manage",
                    "skills",
                    f"{self.workspace} · {name} v{version}\n" + batch.preview(),
                    False,
                    gate.policy.timeout_seconds,
                )
            )
            != Answer.ONCE
        ):
            raise PermissionError("복구 승인 미완료")
        check()
        gate.execution_started()
        apply_batch(batch)
