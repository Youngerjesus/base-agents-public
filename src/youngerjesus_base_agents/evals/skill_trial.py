"""새 대화와 격리된 작업 사본에서 004의 실제 한 턴을 실행한다."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from ..agent import prompt_refresh
from ..agent.context_breakdown import ContextLimits
from ..agent.context_engine import ContextEngine
from ..agent.session_persistence import Conversation
from ..agent.turn_api_call import ResponsesModel
from ..approval.gate import ApprovalGate
from ..hermes_state import open_session_db
from ..persistence.conversation.sessions import Scope
from ..run_agent import AIAgent
from ..terminal_backends.local import LocalEnvironment
from ..terminal_backends.process_registry import ProcessRegistry
from ..tools.builtin.files.tool import file_tools
from ..tools.skills_tool import register_skills
from ..tools.terminal_tool import register_terminal
from ..tools.todo_tool import register_todos
from .single_run import Task, single_run
from .skill_benchmark import grade, inspect_files, materialize


def trial(case, skills, config, policy, budget, trace):
    terminal = config["terminal"]
    workspace = config["workspace"]
    effort = workspace.get("reasoning_effort")
    with TemporaryDirectory() as folder, ExitStack() as stack:
        root = (Path(folder) / "work").resolve()
        root.mkdir()
        home = root.parent / "profile"
        before = {name: content.encode() for name, content in case.files.items()} | skills
        materialize(root, before)
        scope = Scope("terminal", budget.model, str(root))
        chat = Conversation(stack.enter_context(open_session_db(home / "state.db", scope)))
        gate = ApprovalGate(root, policy)
        gate.protect_skills = True
        registry = stack.enter_context(file_tools(root, writable=True, gate=gate))
        stack.callback(register_terminal(registry, root, terminal).close)
        register_todos(registry, lambda: chat)
        prompt_refresh.configure(registry, home, config["prompt"]["max_chars"])
        settings = {key: config["skills"][key] for key in ("auto_load", "disabled")}
        register_skills(registry, settings, trust_project=True)
        prompt_refresh.activate(registry, chat)
        if not registry.skills or registry.skills.problems or (skills and not registry.skills.entries):
            raise ValueError("평가할 스킬을 읽을 수 없습니다")
        model = ResponsesModel(budget, budget.model, registry, lambda _: None, effort)
        engine = ContextEngine(ContextLimits(**config["context"]), registry, chat)
        agent = AIAgent(model, workspace["max_model_calls"], lambda _: None, registry, engine,
                        config["max_identical_failures"])
        events = []
        spent = budget.spent
        with trace.open("x", encoding="utf-8") as stream:
            result = single_run(agent, Task(case.question), budget.model, stream, conversation=chat,
                                on_event=lambda row, request: events.append(row))
        if result.error and result.metrics["termination_reason"] != "model_call_limit":
            raise ValueError("평가 턴 실패 · " + result.error)
        after = inspect_files(root)
        checks = ProcessRegistry(LocalEnvironment(root, policy.protected_files, protect_skills=True),
                                 terminal["output_bytes"])
        stack.callback(checks.close)

        def check(command):
            timeout = min(terminal["default_timeout"], budget.remaining())
            outcome = checks.launch(command, False, timeout)
            budget.remaining()
            if outcome["status"] not in ("completed", "failed"):
                raise ValueError("독립 검사 실행 오류")
            return outcome["exit_code"] == 0

        scored = grade(case, result.answer, events, before, after, check)
        return dict(case=case.id, group=case.group, **scored,
                    recovered=scored["passed"] and any(e["event"]=="ToolCallFailed" or
                        (e["event"]=="CommandResult" and e.get("exit_code") not in (0,None)) for e in events), estimated_usd=budget.spent - spent,
                    metrics=result.metrics | {"task_success": scored["passed"]})
