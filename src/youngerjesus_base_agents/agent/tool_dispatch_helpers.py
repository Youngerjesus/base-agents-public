"""Hermes와 같은 순서 보존 구간 계획. 독립된 파일과 웹 조회만 작업자에게 넘긴다."""

from pathlib import Path

from ..approval.context import Decision
from ..tools.builtin.files.guards import path_key
from ..tools.toolsets import TOOLSETS
from .messages import ToolCall

WRITES = {"write_file", "patch"}
FILES = WRITES | {"read_file", "search_files"}


def _scope(call, registry):
    if not isinstance(call, ToolCall) or not registry.is_builtin(call.name):
        return None
    if (registry.discovery and registry.discovery.enabled != "off"
            and call.name in registry.discovery.defer_tools and call.origin):
        return None
    if call.name in TOOLSETS["web"]:
        if registry.gate and registry.gate.evaluate(call.name, call.arguments)[0] != Decision.ALLOW:
            return None
        # 외부 조회는 읽기끼리 합친다. 파일 변경과는 순서를 지킨다.
        return Path("."), False, False
    if call.name not in FILES:
        return None
    path = call.arguments.get("path")
    if not isinstance(path, str):
        return None
    try:
        key = Path(path_key(path))
        if call.name in WRITES and key.parts[:1] == ("skills",):
            return None  # 스킬 승인·원장은 CLI 스레드 소유다.
        if registry.gate and registry.gate.evaluate(call.name, call.arguments)[0] != Decision.ALLOW:
            return None
    except (ValueError, OSError):
        return None
    # 조각 읽기는 동일한 파일의 이전 페이지로부터 편집 근거를 이어받는다.
    page = call.name == "read_file" and any(call.arguments.get(k) is not None for k in ("offset", "limit"))
    return key, call.name in WRITES, page


def plan_tool_batch_segments(calls, registry):
    """앞 구간을 뛰어넘지 않는다. 길이 1은 순차 실행이다."""
    if not registry or registry.parallel_workers == 1 or len(calls) == 1:
        for call in calls:
            yield [call]
        return
    group, reserved = [], []
    for call in calls:
        scope = _scope(call, registry)
        if scope is None:
            if group:
                yield group
                group, reserved = [], []
            yield [call]
            continue
        path, write, page = scope
        if any(((write or other_write) and (path.is_relative_to(other) or other.is_relative_to(path)))
               or ((page or other_page) and path == other) for other, other_write, other_page in reserved):
            yield group
            group, reserved = [], []
        group.append(call)
        reserved.append(scope)
    if group:
        yield group
