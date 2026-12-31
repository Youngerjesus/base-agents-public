"""로컬 저장소 안에서 자식 전용 Git checkout을 만들고 재개 시 동일성을 확인한다."""

import os
from pathlib import Path
import re
import subprocess

from ...tools.registry import InvalidToolArguments


def _git(root, *args):
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_NO_LAZY_FETCH="1", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull)
    command = ["git", "-c", "core.hooksPath=" + os.devnull, "-c", "core.fsmonitor=false",
               "-c", "protocol.allow=never", "-c", "submodule.recurse=false", *args]
    try:
        return subprocess.run(command, env=env, cwd=root, check=True, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise InvalidToolArguments("Git 작업 공간을 확인할 수 없습니다. 커밋과 저장소 루트를 확인하세요") from error


def open_worktree(root: Path, identifier: str, options: dict, *, resume=False):
    if not re.fullmatch(r"sa-[0-9a-f]{32}", identifier) or Path(_git(root, "rev-parse", "--show-toplevel")).resolve() != root:
        raise InvalidToolArguments("작업 공간 격리는 Git 저장소 루트에서만 가능합니다")
    folder = root / ".worktrees"
    path = folder / identifier
    if folder.is_symlink() or path.is_symlink():
        raise InvalidToolArguments("연결된 작업 공간은 사용할 수 없습니다")
    if not resume:
        if path.exists():
            raise InvalidToolArguments("작업 공간이 이미 존재합니다")
        folder.mkdir(mode=0o700, exist_ok=True)
        base = _git(root, "rev-parse", "--verify", "HEAD")
        # checkout에서 저장소가 지정한 필터를 실행하지 않는다.
        filters = _git(root, "config", "--local", "--name-only", "--list").splitlines()
        overrides = []
        for key in filters:
            if key.startswith("filter.") and key.endswith((".smudge", ".process", ".required")):
                overrides.extend(["-c", key + ("=false" if key.endswith(".required") else "=")])
        _git(root, *overrides, "worktree", "add", "--detach", str(path), base)
        options["worktree"] = {"path": str(path.relative_to(root)), "base": base,
                               "identity": [path.stat().st_dev, path.stat().st_ino]}
    info = options["worktree"]
    if (not path.is_dir() or [path.stat().st_dev, path.stat().st_ino] != info["identity"]
            or path.resolve() != path or info["path"] != str(path.relative_to(root))
            or Path(_git(path, "rev-parse", "--show-toplevel")).resolve() != path
            or _git(path, "rev-parse", "--path-format=absolute", "--git-common-dir") !=
               _git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")):
        raise InvalidToolArguments("기존 자식 작업 공간이 사라졌거나 교체됐습니다")
    return path
