"""사용자가 선택한 파일로만 초기 상태와 결과를 재현한다."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ..approval.context import Decision
from ..approval.detection.patterns import inspect_command
from ..approval.detection.secrets import safe_text
from ..evals.skill_benchmark import materialize
from ..terminal_backends.local import LocalEnvironment
from ..terminal_backends.process_registry import ProcessRegistry
from ..tools.builtin.files.tool import _directory, _read_bytes, _relative


def checked_path(name):
    p = _relative(name)
    if (
        not p.parts
        or str(p) != name
        or "\\" in name
        or not safe_text(name)
        or p.parts[0].casefold() in {"skills", "benchmarks"}
        or p.name.casefold() in {"id_rsa", "id_ed25519", "credentials", "credentials.json"}
        or p.suffix.casefold() in {".key", ".pem", ".p12", ".pfx"}
    ):
        raise ValueError("실습용 일반 파일만 지정하세요")
    return p


def capture(library, paths, *, missing_ok=False):
    files = {}
    for name in paths:
        p = checked_path(name)
        try:
            with _directory(library.root_fd, p.parent) as fd:
                data = _read_bytes(fd, p.name, library.excluded).decode()
        except FileNotFoundError:
            if missing_ok:
                continue
            raise
        if not safe_text(data):
            raise ValueError("비밀 또는 바이너리 의심 파일은 저장할 수 없습니다")
        files[name] = data
    return files


def replay(files, checks, policy, terminal):
    if any(policy.tools.get(t) != "allow" for t in ("terminal", "read_file")):
        raise ValueError("재현에는 읽기와 격리 셸 허용이 필요합니다")
    for cmd in checks:
        if not cmd.strip() or not safe_text(cmd) or inspect_command(cmd, policy.deny)[0] != Decision.ALLOW:
            raise ValueError("재현에 허용되지 않은 검사 명령입니다")
    rows = []
    for command in checks:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            materialize(root, {str(checked_path(k)): v.encode() for k, v in files.items()})
            env = LocalEnvironment(root, policy.protected_files, protect_skills=True)
            with closing(ProcessRegistry(env, terminal["output_bytes"])) as runner:
                result = runner.launch(command, False, terminal["default_timeout"])
                if result["status"] not in ("completed", "failed"):
                    raise ValueError("격리 검사 미완료 · " + result["status"])
                rows.append(dict(command=command, status=result["status"], exit_code=result["exit_code"]))
    return rows
