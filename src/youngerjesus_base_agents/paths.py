"""소스와 설치본 모두 호출한 프로젝트의 설정과 분리해 기본값을 읽는다."""

from importlib.metadata import version
from pathlib import Path
import tomllib

_PACKAGE = Path(__file__).resolve().parent
_SOURCE = _PACKAGE.parent.name == "src" and (_PACKAGE.parents[1] / "pyproject.toml").is_file()
ROOT = _PACKAGE.parents[1] if _SOURCE else _PACKAGE
DEFAULT_CONFIG = ROOT / "config" / "agent_loop.toml"


def project_version() -> str:
    if _SOURCE:
        with (ROOT / "pyproject.toml").open("rb") as file:
            return tomllib.load(file)["project"]["version"]
    return version("youngerjesus-base-agents")
