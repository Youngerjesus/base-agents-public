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


def project_home(project_name: str) -> Path:
    """앱에서 명시한 이름 하나를 로컬 프로필로 변환한다."""
    if (not isinstance(project_name, str) or not project_name.strip()
            or project_name != project_name.strip() or project_name in (".", "..")
            or "/" in project_name or "\\" in project_name or not project_name.isprintable()):
        raise ValueError("프로젝트 이름은 경로가 아닌 단일 폴더 이름이어야 합니다")
    parent = Path.home() / ("." + project_name)
    home = parent / "base_agents"
    if parent.is_symlink() or home.is_symlink():
        raise ValueError("프로젝트 프로필 경로에 심볼릭 링크를 사용할 수 없습니다")
    return home


def cli_home(root: Path, project_name: str | None) -> Path:
    import os
    if project_name is not None:
        return project_home(project_name)
    # 사용자가 직접 지정한 기존 프로필은 그대로 연다. 예전 기본 DB는 자동으로 열지 않는다.
    if legacy := os.environ.get("HERMES_CLONE_HOME"):
        return Path(legacy).expanduser().resolve()
    project = next((p for p in (root, *root.parents) if (p / ".git").exists()), root)
    return project_home(project.name or "root")
