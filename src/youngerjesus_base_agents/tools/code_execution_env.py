"""일반 셸과 달리 작업 폴더도 직접 열지 않는 로컬 계산 전용 프로세스."""

import os
from pathlib import Path
import subprocess
import sys
import sysconfig

from ..terminal_backends.local import SANDBOX

# 실행 파일과 표준 라이브러리, 런타임이 링크하는 동적 라이브러리만 허용한다.
# Homebrew의 gettext는 opt 링크와 실제 Cellar 경로가 모두 필요하다.
PROFILE = r"""
(version 1)
(deny default)
(import "dyld-support.sb")
(allow process-exec (literal (param "PYTHON")))
(allow sysctl-read)
(allow file-read-metadata (path-ancestors (param "PYTHON")) (path-ancestors (param "STDLIB")))
(allow file-read* (literal "/opt/homebrew/opt/gettext") (literal "/usr/local/opt/gettext"))
(allow file-read* file-map-executable
  (literal (param "PYTHON")) (literal (param "LIB")) (subpath (param "STDLIB"))
  (regex #"^/(opt/homebrew|usr/local)/(Cellar/gettext/[^/]+|opt/gettext)/lib/libintl[.0-9]*[.]dylib$")
  (subpath "/usr/lib") (subpath "/System/Library") (literal "/dev/null") (literal "/dev/urandom"))
(deny file-read* (subpath (param "PACKAGES")))
(deny network*)
"""


def spawn_kernel():
    if sys.platform != "darwin" or not os.access(SANDBOX, os.X_OK):
        raise OSError("Python 격리를 사용할 수 없습니다")
    python = Path(sys.executable).resolve(strict=True)
    stdlib = Path(sysconfig.get_path("stdlib")).resolve(strict=True)
    library = Path(sysconfig.get_config_var("LIBDIR")) / sysconfig.get_config_var("LDLIBRARY")
    runner = Path(__file__).with_name("code_kernel_runner.py").read_text(encoding="utf-8")
    command = [SANDBOX, "-D", f"PYTHON={python}", "-D", f"STDLIB={stdlib}", "-D", f"LIB={library}",
               "-D", f"PACKAGES={stdlib / 'site-packages'}", "-p", PROFILE,
               str(python), "-I", "-S", "-B", "-u", "-c", runner]
    return subprocess.Popen(command, cwd="/", env={"LC_ALL": "C"}, close_fds=True,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            start_new_session=True, bufsize=0)
