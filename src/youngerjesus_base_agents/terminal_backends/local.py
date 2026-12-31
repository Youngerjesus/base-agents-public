"""macOS 기본 거부 프로필로만 작업 폴더의 셸을 실행한다."""

from collections import deque
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

SANDBOX = "/usr/bin/sandbox-exec"
PROFILE = """
(version 1)
(deny default)
(import "dyld-support.sb")
(allow process-exec process-fork sysctl-read)
(allow file-read* file-map-executable
  (subpath "/bin") (subpath "/usr/bin") (subpath "/usr/lib")
  (subpath "/System/Library") (literal "/private/var/select/sh") (literal "/dev/null"))
(allow file-read-metadata (path-ancestors (param "ROOT")))
(allow file-read* file-write* (subpath (param "ROOT")))
(deny network*)
(deny file-read* file-write* (regex (param "HIDDEN")))
(allow file-write-data (literal "/dev/null"))
"""


def _check_link(root: Path, link: Path, protected: set[str], protect_skills: bool) -> None:
    """최종 경로가 다시 내부로 들어오더라도 외부·숨김 폴더를 경유하지 않는다."""
    relative = link.relative_to(root)
    pending = deque(relative.parts)
    current = root
    seen = set()

    def refuse(reason):
        raise ValueError(f"터미널 링크 차단 · {str(relative)!r} · {reason}")

    while pending:
        part = pending.popleft()
        if part == "..":
            if current == root:
                refuse("작업 폴더 밖")
            current = current.parent
            continue
        if part.startswith("."):
            refuse("숨김 경로")
        if part.casefold() in protected or (protect_skills and current == root and part.casefold() == "skills"):
            refuse("보호된 경로")
        path = current / part
        try:
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                if path in seen:
                    refuse("순환 링크")
                seen.add(path)
                target = path.readlink()
                if target.is_absolute():
                    if not target.is_relative_to(root):
                        refuse("작업 폴더 밖")
                    target = target.relative_to(root)
                    current = root
                pending.extendleft(reversed(target.parts))
                continue
        except OSError as exc:
            raise ValueError(f"터미널 링크 대상 확인 실패 · {str(relative)!r}") from exc
        if not stat.S_ISDIR(info.st_mode) and (pending or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            refuse("일반 파일 또는 폴더가 아님")
        current = path
    # 마지막 대상이 실제 OS 경로 해석과 같은지 확인한다. 실행 중 접근은 격리 프로필이 제한한다.
    try:
        if not os.path.samestat(link.stat(), current.lstat()):
            refuse("검사 중 대상 변경")
    except OSError as exc:
        raise ValueError(f"터미널 링크 대상 확인 실패 · {str(relative)!r}") from exc


def _check_tree(root: Path, protected: set[str], *, protect_skills=False) -> set[Path]:
    parents = set()

    def fail(error):
        raise error

    for directory, dirs, names, fd in os.fwalk(root, onerror=fail, follow_symlinks=False):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        for name in [*dirs, *names]:
            if name.startswith("."):
                continue
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                _check_link(root, Path(directory) / name, protected, protect_skills)
                continue
            if stat.S_ISDIR(info.st_mode):
                continue
            if name.casefold() in protected:
                parent = Path(directory)
                while parent != root:
                    parents.add(parent)
                    parent = parent.parent
            # 하드 링크는 폴더 밖 원본과 같은 바이트를 공유한다.
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                relative = (Path(directory) / name).relative_to(root)
                raise ValueError(f"터미널 하드 링크 또는 특수 파일 차단 · {str(relative)!r}")
    return parents


def _literal_pattern(name):
    return "".join(f"[{c.lower()}{c.upper()}]" if c.isalpha() else re.escape(c) for c in name)


class LocalEnvironment:
    def __init__(self, root: Path, protected_files=(), *, protect_skills=False):
        if sys.platform != "darwin" or not os.access(SANDBOX, os.X_OK):
            raise ValueError("명령 격리를 사용할 수 없습니다. macOS sandbox-exec가 필요합니다")
        if root.is_symlink():
            raise ValueError("작업 폴더 링크를 사용할 수 없습니다")
        self.root = root.resolve(strict=True)
        if Path.home().resolve().is_relative_to(self.root):
            raise ValueError("개인 폴더 전체를 터미널에 연결할 수 없습니다")
        self.identity = self.root.stat()
        hidden = "^" + re.escape(str(self.root)) + "/(.*/)?[.]"
        self.protect_skills = protect_skills
        self.protected = {name.casefold() for name in protected_files}
        self.params = [SANDBOX, "-D", f"ROOT={self.root}", "-D", f"HIDDEN={hidden}"]
        self.profile = PROFILE
        if self.protected:
            names = "|".join(map(_literal_pattern, sorted(self.protected)))
            self.params.extend(["-D", f"PROTECTED=/({names})$"])
            self.profile += '(deny file-write* (regex (param "PROTECTED")))\n'
        if protect_skills:
            # 스크립트는 읽고 실행할 수 있지만 승인한 내용만 스킬 저장소에 반영한다.
            skill_tree = "^" + re.escape(str(self.root)) + "/" + _literal_pattern("skills") + "(/|$)"
            self.params.extend(["-D", f"SKILLS={skill_tree}"])
            self.profile += '(deny file-write* (regex (param "SKILLS")))\n'
        self.options = dict(cwd=self.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, start_new_session=True, close_fds=True,
                            env={"PATH": "/usr/bin:/bin", "HOME": str(self.root), "TMPDIR": str(self.root),
                                 "LC_ALL": "C"})
        # 격리 프로그램이 실제 셸을 시작할 수 있어야 모델에 도구를 노출한다.
        probe = subprocess.run(self._command("printf ready"), **self.options)
        if probe.returncode or probe.stdout != b"ready":
            raise ValueError("명령 격리 초기화 실패")

    def start(self, command: str):
        if not os.path.samestat(self.identity, self.root.lstat()):
            raise ValueError("작업 폴더가 변경됐습니다")
        return subprocess.Popen(self._command(command), **self.options)

    def _command(self, command):
        profile = self.profile
        params = self.params.copy()
        # 지침 파일이 들어 있는 상위 디렉터리 자체의 이동도 차단한다.
        parents = _check_tree(self.root, self.protected, protect_skills=self.protect_skills)
        for i, path in enumerate(sorted(parents)):
            params.extend(["-D", f"PARENT{i}={path}"])
            profile += f'(deny file-write-unlink (literal (param "PARENT{i}")))\n'
        return [*params, "-p", profile, "/bin/sh", "-c", command]
