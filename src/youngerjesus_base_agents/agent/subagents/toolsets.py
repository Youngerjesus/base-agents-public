"""부모의 도구 묶음과 차단 정책을 좁히고 실행 자원은 자식마다 새로 연다."""

from contextlib import contextmanager
from copy import deepcopy
import os

from ...approval.gate import ApprovalGate
from ...tools.builtin.files.tool import file_tools
from ...tools.registry import ToolRegistry
from ...tools.terminal_tool import register_terminal
from ...tools.toolsets import BUNDLES, TOOLSETS


def resolve_child_tools(parent: ToolRegistry, toolsets: list[str]) -> set[str]:
    groups = {part for name in toolsets for part in BUNDLES.get(name, (name,))}
    names = {name for group in groups for name in TOOLSETS[group]}
    # 030의 공유 폴더 경계. 복합 묶음이나 새 묶음에 섞인 부모 전용 도구도 제외한다.
    eligible = TOOLSETS["files"] | TOOLSETS["terminal"] | TOOLSETS["web"]
    # deny는 명세에서 숨기고 강제 호출 시에도 원래 승인 경계에서 차단·기록한다.
    return names.intersection(parent.registered_names, eligible)


@contextmanager
def child_tools(parent: ToolRegistry, terminal: dict | None, toolsets: list[str], worktree=None):
    original = parent.gate
    gate = ApprovalGate(original.state.root, original.policy, excluded=original.excluded)
    gate.state = deepcopy(original.state)
    if worktree:
        gate.state.root = worktree
    gate.state.grants.clear()
    gate.protect_skills = original.protect_skills
    names = resolve_child_tools(parent, toolsets)
    with file_tools(gate.state.root, writable=True, gate=gate, excluded=gate.excluded) as registry:
        expected = worktree.stat() if worktree else os.fstat(parent.workspace_fd)
        if not os.path.samestat(expected, os.fstat(registry.workspace_fd)):
            raise PermissionError("작업 폴더 변경")
        registry.parallel_workers = parent.parallel_workers
        registry.tool_caps = parent.tool_caps
        registry.limits = parent.limits
        registry.loop_settings = parent.loop_settings
        jobs = None
        try:
            if terminal is not None and "terminal" in names and gate.policy.tools.get("terminal") != "deny":
                jobs = register_terminal(registry, gate.state.root, terminal)
                # 생성 도중 실패해도 이 실행 범위가 회수한다. 부모의 종료 훅과 공유하지 않는다.
                registry.finish_turn = None
                if parent.background:
                    registry.cancel_commands = jobs.interrupt
            if parent.web and names & TOOLSETS["web"]:
                from ...tools.web_tools import register_web
                register_web(registry, parent.web, names)
            registry.restrict_to(names)
            yield registry
        finally:
            if jobs is not None:
                jobs.close()
