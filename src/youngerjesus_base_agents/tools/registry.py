"""모델에 공개하는 명세와 실제로 호출할 함수를 한 곳에 등록한다."""

from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .toolsets import select_tools

if TYPE_CHECKING:
    from .code_kernel import SessionKernel
    from .results import ResultBudget
    from .builtin.files.operations import FileOperations
    from ..approval.gate import ApprovalGate
    from ..agent.prompt_builder import PromptBuilder
    from ..agent.subagents.reports import ReportStore
    from ..agent.subagents.background import BackgroundDelegations
    from ..agent.subagents.registry import ChildControl
    from ..agent.skill_utils import SkillLibrary
    from ..agent.system_prompt import SystemPrompt


class UnknownTool(ValueError):
    """등록되지 않은 이름이다."""


class InvalidToolArguments(ValueError):
    """모델이 인자를 고치면 다시 실행할 수 있다."""


@dataclass
class ToolRegistry:
    parallel_workers: int = field(default=1, kw_only=True)
    execution_scope: Callable = field(default=nullcontext, kw_only=True, repr=False)
    finish_turn: Callable[[], None] | None = field(default=None, kw_only=True, repr=False)
    depth: int = field(default=0, kw_only=True)
    output_contract: object = field(default=None, kw_only=True, repr=False)
    cache_scope: str = field(default="", kw_only=True, repr=False)
    loop_settings: dict = field(default_factory=dict, kw_only=True)
    loop_notice: str = field(default="", kw_only=True)
    child_control: "ChildControl | None" = field(default=None, kw_only=True, repr=False)
    cancel_commands: Callable | None = field(default=None, kw_only=True, repr=False)
    resumable_child: bool = field(default=False, kw_only=True)
    cross_session: bool = field(default=False, kw_only=True)
    web: object = None
    discovery: object = None
    model_limits: object = None
    limits: object = None
    tool_caps: object = None
    run_settings: object = field(default=None, kw_only=True)
    run_budget: object = field(default=None, kw_only=True)
    budget_notice: str = field(default="", kw_only=True)
    iterations: object = field(default=None, kw_only=True)
    remaining_calls: int | None = field(default=None, kw_only=True)
    kernel: "SessionKernel | None" = field(default=None, kw_only=True, repr=False)
    result_budget: "ResultBudget | None" = field(default=None, kw_only=True, repr=False)
    background: "BackgroundDelegations | None" = field(default=None, kw_only=True, repr=False)
    reports: "ReportStore | None" = field(default=None, kw_only=True, repr=False)
    delegated_calls: int = field(default=0, init=False)
    reminder: Callable[[tuple], str] = field(default=lambda history: "", kw_only=True, repr=False)
    gate: "ApprovalGate | None" = field(default=None, kw_only=True)
    files: "FileOperations | None" = field(default=None, kw_only=True, repr=False)
    workspace_fd: int | None = field(default=None, kw_only=True, repr=False)
    skills: "SkillLibrary | None" = field(default=None, kw_only=True, repr=False)
    prompt_builder: "PromptBuilder | None" = field(default=None, kw_only=True, repr=False)
    prompt: "SystemPrompt | None" = field(default=None, kw_only=True, repr=False)
    _handlers: dict[str, Callable[..., str]] = field(default_factory=dict)
    _definitions: list[dict] = field(default_factory=list)
    _builtins: set[str] = field(default_factory=set, repr=False, kw_only=True)

    def is_builtin(self, name: str) -> bool:
        return name in self._builtins

    def resolve_name(self, name: str) -> str:
        if name == "process" and name not in self._handlers and self.is_builtin("process_manage"):
            return "process_manage"
        return name

    def register_builtin(self, name: str, description: str, properties: dict, handler: Callable) -> None:
        """Only built-in tools participate in CLI-specific argument and result handling."""
        self.register(name, description, properties, handler)
        self._builtins.add(name)

    @property
    def child_budget(self) -> int:
        # remaining_calls에는 위임을 요청하는 호출도 들어 있다. 부모의 다음 호출을 한 번 남긴다.
        from ..agent.iteration_budget import UNLIMITED
        if self.remaining_calls == UNLIMITED:
            return UNLIMITED
        return max(0, (self.remaining_calls or 0) - 2)

    @property
    def spawn_slots(self):
        if self.run_budget:
            return min(self.child_budget, self.run_budget.remaining("max_subagents"))
        return min(self.child_budget, (self.tool_caps or {}).get("max_subagents") or self.child_budget)

    @property
    def memory_store(self):
        return self.gate.memory.store if self.gate and self.gate.memory else None

    @property
    def registered_names(self):
        return tuple(self._handlers)

    @property
    def definitions(self):
        return select_tools(self._definitions, self.gate.policy.tools) if self.gate else self._definitions

    def restrict_to(self, names: set[str]) -> None:
        """도구를 새로 구성한 직후 명세와 직접 실행 경로를 함께 좁힌다."""
        if "process" in names and self.resolve_name("process") == "process_manage":
            names = names | {"process_manage"}
        self._builtins = self._builtins.intersection(names)
        self._definitions = [d for d in self._definitions if d["name"] in names]
        self._handlers = {n: handler for n, handler in self._handlers.items() if n in names}

    def register(self, name: str, description: str, properties: dict, handler: Callable) -> None:
        if name in self._handlers:
            raise ValueError(f"중복 도구 {name}")
        self._definitions.append({
            "type": "function", "name": name, "description": description, "strict": True,
            "parameters": {
                "type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False,
            },
        })
        self._handlers[name] = handler

    def prepare(self, name: str, arguments: dict):
        from jsonschema import Draft202012Validator

        name = self.resolve_name(name)
        if name not in self._handlers:
            raise UnknownTool(f"미등록 도구 {name}")
        schema = next(item["parameters"] for item in self._definitions if item["name"] == name)
        if self.is_builtin(name):
            arguments = self._builtin_arguments(name, schema, arguments)
        if not Draft202012Validator(schema).is_valid(arguments):
            raise InvalidToolArguments("도구 인자 형식 오류")
        return name, arguments

    def _builtin_arguments(self, name, schema, arguments):
        if name == "read_file" and "offset" in schema["properties"]:
            arguments = {"offset": None, "limit": None} | arguments
        if name == "clarify" and isinstance(arguments.get("questions"), list):
            arguments = arguments | {"questions": [
                {"choices": None, "multi_select": False} | q if isinstance(q, dict) else q
                for q in arguments["questions"]
            ]}
        if name == "web_extract":
            arguments = {"char_limit": None} | arguments
        if name == "web_search":
            arguments = {"limit": None} | arguments
        if name == "execute_code":
            arguments = {"reset": False} | arguments
        if name == "read_tool_result":
            arguments = {"pattern": None} | arguments
        if name == "session_search" and self.cross_session:
            # Responses의 strict 명세는 선택 인자도 null로 채운다. 로컬 호출도 같은 방식으로 검증한다.
            arguments = dict.fromkeys(schema["properties"]) | arguments
        if name == "delegate_task" and "action" in schema["properties"]:
            arguments = {"action": "spawn", "tasks": None, "subagent_id": None, "message": None} | arguments
        if name == "delegate_task" and isinstance(arguments.get("tasks"), list):
            # Responses의 strict 명세에서 배경이 없으면 null을 사용한다.
            import json
            optional = dict.fromkeys(schema["properties"]["tasks"]["items"]["properties"])
            tasks = []
            for task in arguments["tasks"]:
                if not isinstance(task, dict):
                    raise InvalidToolArguments("위임 작업은 객체여야 합니다")
                task = optional | task
                if isinstance(task.get("output_schema"), dict):
                    task["output_schema"] = json.dumps(task["output_schema"], ensure_ascii=False)
                tasks.append(task)
            arguments = arguments | {"tasks": tasks}
        return arguments

    def execute(self, name: str, arguments: dict) -> str:
        name, arguments = self.prepare(name, arguments)
        with self.execution_scope(name):
            if self.gate:
                # 승인 콜백을 기다리는 중 호출자가 바꾼 인자가 실행되지 않게 고정한다.
                arguments = deepcopy(arguments)
                prepared = self.gate.authorize(name, arguments)
                if prepared is not None:
                    arguments = prepared
                self.gate.execution_started()
            if self.child_control:
                # 파일 잠금·승인을 기다리던 중에 중단된 자식은 실행하지 않는다.
                self.child_control.check()
            return self._handlers[name](**arguments)
