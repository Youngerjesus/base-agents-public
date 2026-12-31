"""설정은 실행 전에 검증한다. 대화 본문에서는 권한을 읽지 않는다."""

from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

from ..tools.toolsets import KNOWN


class Decision(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    HUMAN = "require_human"
    DENY = "deny"


@dataclass(frozen=True)
class Policy:
    mode: str
    timeout_seconds: int
    deny: list[str]
    protected_files: list[str]
    tools: dict[str, str]

    def rule(self, name):
        rule = self.tools.get("process_manage" if name == "process" else name, "allow")
        if name == "execute_code" and rule != "deny":
            terminal = self.tools.get("terminal", "allow")
            if terminal != "allow":
                return terminal
        return rule

    @classmethod
    def default(cls):
        import tomllib
        from ..agent.tool_guardrails import DEFAULT_CONFIG
        return cls.load(tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))["approvals"], {})

    @classmethod
    def load(cls, defaults, overrides):
        if not isinstance(overrides, dict):
            raise ValueError("approvals 설정은 표여야 합니다")
        try:
            policy = cls(**(defaults | overrides))
        except TypeError as error:
            raise ValueError("approvals 설정 항목을 확인하세요") from error
        if policy.mode not in ("manual", "yolo"):
            raise ValueError("approvals.mode는 manual 또는 yolo여야 합니다")
        if type(policy.timeout_seconds) is not int or policy.timeout_seconds <= 0:
            raise ValueError("approvals.timeout_seconds는 양의 정수여야 합니다")
        if not isinstance(policy.tools, dict) or any(
            name not in KNOWN or rule not in ("allow", "ask", "deny") for name, rule in policy.tools.items()
        ):
            raise ValueError("approvals.tools의 이름과 권한을 확인하세요")
        if "process" in policy.tools:
            tools = dict(policy.tools)
            legacy = tools.pop("process")
            tools["process_manage"] = max(legacy, tools.get("process_manage", "allow"),
                                          key=("allow", "ask", "deny").index)
            policy = replace(policy, tools=tools)
        for group in (policy.deny, policy.protected_files):
            if not isinstance(group, list) or any(not isinstance(p, str) or not p.strip() for p in group):
                raise ValueError("approvals의 금지 패턴과 보호 파일은 문자열 목록이어야 합니다")
        if any(not p.isascii() or not all(c.isalnum() or c in '._-' for c in p)
               for p in policy.protected_files):
            raise ValueError("protected_files에는 영문 파일명만 지정하세요")
        from ..agent.prompt_builder import HERMES, AGENTS, CLAUDE

        names = {name.casefold(): name for name in (*HERMES, *AGENTS, *CLAUDE, "SOUL.md", "SKILL.md")}
        names.update({name.casefold(): name for name in policy.protected_files})
        return replace(policy, protected_files=list(names.values()))


@dataclass
class ApprovalState:
    root: Path
    yolo: bool
    grants: dict[tuple, tuple] = field(default_factory=dict)
    refused: set[tuple] = field(default_factory=set)
    refused_reads: set[str] = field(default_factory=set)
    refused_paths: set[str] = field(default_factory=set)
    shell_refused: bool = False

    def blocks_retry(self, name: str, key: tuple, path: str | None) -> bool:
        if key in self.refused:
            return True
        if name == "terminal":
            return self.shell_refused or bool(self.refused_paths or self.refused_reads)
        if name in ("read_file", "skill_view"):
            return path in self.refused_reads
        return path is not None and (self.shell_refused or path in self.refused_paths)

    def end_turn(self):
        self.refused.clear()
        self.refused_reads.clear()
        self.refused_paths.clear()
        self.shell_refused = False
