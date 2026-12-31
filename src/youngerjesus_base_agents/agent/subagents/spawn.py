"""부모 스레드에서 자식별 실행 환경을 만들고 실행 자원을 동기 호출 또는 백그라운드 워커에 맡긴다."""

from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from uuid import uuid4

from ...run_agent import AIAgent
from ...tools.registry import InvalidToolArguments
from ...tools.results import ResultBudget
from ..context_compressor import ContextCompressor
from ..system_prompt import build_system_prompt
from ..turn_observer_lifecycle import current_turn
from .batch import Child, execute_and_aggregate
from .config import DelegationSettings
from .context import ChildContext
from .continuation import continue_subagent, parent_scope
from .resumable import ChildSession
from .routes import resolve
from .output_schema import OutputContract, coerce
from .toolsets import child_tools

CHILD_ROLE = """부모가 맡긴 한 가지 작업을 수행하는 하위 에이전트다. 필요한 도구를 직접 선택하라.
부모와 파일을 공유한다. 작업 범위를 지키고 승인·사용자 입력이 필요하면 실행하지 말고 제약을 보고하라.
마지막에는 확인한 사실, 근거 파일과 변경·검사 결과, 미해결 사항만 간결하게 부모에게 전달하라."""


def _build_child_agent(parent, registry, settings, identifier, allowance, selected):
    registry.resumable_child = True
    registry.cache_scope = identifier
    if builder := parent.registry.prompt_builder:
        registry.prompt_builder = replace(builder, root_fd=registry.workspace_fd)
    role = CHILD_ROLE
    if registry.web:
        role += "\n웹 자료를 사용했다면 확인한 값과 해당 출처 URL을 함께 보고하라."
    if registry.gate.state.root != parent.registry.gate.state.root:
        role = role.replace("부모와 파일을 공유한다.", (
            "런타임이 이 자식만의 독립 Git worktree를 생성하고 파일·명령 도구의 루트(.)로 연결했다. "
            "도구에는 . 기준의 상대 경로를 사용한다. 부모 기준 경로를 붙이지 마라. 커밋과 병합은 하지 않는다."))
    registry.prompt = build_system_prompt(registry, registry.prompt_builder, identity=role)
    # 구조화된 사건만 전달한다. 문자열 추적에는 자식의 도구 인자가 포함될 수 있다.
    model = replace(selected, registry=registry, trace=lambda _: None)
    engine = parent.context
    compressor = ContextCompressor(engine.compressor.settings, model.summarize)
    checkpoint = None
    if compressor.settings.checkpoint_required and engine.memory_provider:
        provider = engine.memory_provider(engine.session.session_id)
        if hasattr(provider, "for_child"):
            checkpoint = provider.for_child(identifier)
    budgets = replace(engine.budgets, margins={}) if engine.budgets else None
    limits = budgets.select(model.provider, model.model) if budgets else engine.limits
    registry.discovery = parent.registry.discovery
    registry.model_limits = limits
    context = ChildContext(limits, registry, None, compressor, settings=settings, checkpoint=checkpoint, budgets=budgets)
    from ..iteration_budget import RunSettings
    registry.run_budget = parent.registry.run_budget
    registry.run_settings = RunSettings(settings.max_iterations,
                                        getattr(parent.registry.run_settings, "budget_warning_ratio", None))
    limit = allowance
    return AIAgent(model, limit, model.trace, registry, context, parent.max_identical_failures)


def delegate_task(parent: AIAgent, settings: DelegationSettings, terminal: dict | None, *,
                  tasks: list[dict] | None, action="spawn", subagent_id=None, message=None) -> str:
    resumed = None
    db, root_id, owner = parent_scope(parent)
    depth = parent.registry.depth + 1
    if depth > settings.max_spawn_depth:
        raise InvalidToolArguments("재위임 깊이 한도에 도달했습니다")
    background = parent.registry.background
    if action in ("steer", "stop"):
        if not background or tasks is not None or not subagent_id:
            raise InvalidToolArguments("실행 중인 자식 ID를 지정하고 tasks는 null로 두세요")
        result = background.control(root_id, action, subagent_id, message)
        return json.dumps(result, ensure_ascii=False)
    if action == "list":
        if not background or any(x is not None for x in (tasks, subagent_id, message)):
            raise InvalidToolArguments("목록 조회에는 다른 인자를 null로 지정하세요")
        return json.dumps({"children": background.list_children(root_id)}, ensure_ascii=False)
    if action == "continue":
        if background and any(row["subagent_id"] == subagent_id for row in background.list_children(root_id)):
            raise InvalidToolArguments("아직 결과를 전달하지 않은 자식입니다")
        if tasks is not None:
            raise InvalidToolArguments("재개 시 tasks는 null입니다")
        resumed = continue_subagent(parent, subagent_id, message)
        tasks = [{"goal": message, "context": None}]
    elif subagent_id is not None or message is not None:
        raise InvalidToolArguments("새 작업에는 tasks만 지정하세요")
    if not tasks or any(not task["goal"].strip() for task in tasks):
        raise InvalidToolArguments("위임할 목표가 비었습니다")
    available = min(parent.registry.spawn_slots, settings.max_concurrent_children)
    if len(tasks) > available:
        raise InvalidToolArguments(f"한도와 부모의 답변 몫을 고려해 지금은 최대 {available}건을 위임할 수 있습니다")
    allowance = parent.registry.child_budget
    fallback = background.fallback(len(tasks), allowance) if background else None
    from ..iteration_budget import UNLIMITED
    if background and not fallback and allowance != UNLIMITED:
        # 자동 턴 1회와, 가능하면 부모가 도구를 직접 쓸 1회를 따로 둔다.
        allowance = max(len(tasks), allowance - 2)
    share, extra = (UNLIMITED, 0) if allowance == UNLIMITED else divmod(allowance, len(tasks))
    schemas = [coerce(task.get("output_schema")) for task in tasks]
    if parent.registry.run_budget:
        parent.registry.run_budget.claim("max_subagents", len(tasks))
    files = parent.registry.files
    before = files.snapshot()
    with ExitStack() as stack:
        children = []
        for index, task in enumerate(tasks):
            message = task["goal"]
            if context := task["context"]:
                message = f"CONTEXT:\n{context}\n\nTASK:\n{message}"
            identifier = resumed.identifier if resumed else "sa-" + uuid4().hex
            resources = stack.enter_context(ExitStack())
            options = resumed.options if resumed else {"owner": owner, "role": task.get("role") or "leaf"}
            selected, toolsets = resolve(parent.model, settings, task, options)
            if resumed and selected.model != resumed.model:
                raise InvalidToolArguments("재개한 자식의 모델이 변경됐습니다")
            orchestrator = options.get("role") == "orchestrator"
            if orchestrator:
                allowed = "delegation" in toolsets
                if (depth >= settings.max_spawn_depth or not allowed
                        or parent.registry.gate.policy.rule("delegate_task") != "allow"):
                    raise InvalidToolArguments("깊이나 도구 정책상 재위임 역할을 사용할 수 없습니다")
            if schemas[index] is not None:
                options["output_schema"] = schemas[index]
            worktree = None
            if task.get("isolation") == "worktree" or "worktree" in options:
                from .worktree import open_worktree
                worktree = open_worktree(parent.registry.gate.state.root, identifier, options, resume=bool(resumed))
            registry = resources.enter_context(child_tools(parent.registry, terminal, toolsets, worktree))
            registry.depth = depth
            if "output_schema" in options:
                contract = registry.output_contract = OutputContract(options["output_schema"], settings.output_retries)
                message += "\n" + contract.instruction()
            if resumed:
                registry.restrict_to(set(resumed.tools))
            agent = _build_child_agent(parent, registry, settings, identifier, share + (index < extra), selected)
            if orchestrator:
                from ...tools.delegate_task_tool import register_actions
                register_actions(agent, settings, terminal, ["spawn", "continue"], "하위 작업을 동기식으로 다시 맡길 수 있다. ")
                registry.prompt = replace(registry.prompt, stable=registry.prompt.stable +
                                          "\n너는 조정 역할이다. 필요한 작업을 delegate_task로 다시 맡기고 결과를 종합하라.")
            agent.context.lifecycle = resumed or ChildSession(
                Path(db.execute("PRAGMA database_list").fetchone()[2]), root_id, identifier,
                agent.model.model, [d["name"] for d in registry.definitions], options=options)
            if budget := parent.registry.result_budget:
                ResultBudget(agent.context, budget.config, budget.page_chars)
            children.append(Child(index, identifier, message, agent, resources))
        if background and not fallback:
            handle = background.dispatch(root_id, children, [t["goal"] for t in tasks],
                                         before, stack, parent.registry)
            return json.dumps(handle, ensure_ascii=False)
        payload = execute_and_aggregate(children, scope=background.tool_scope if background else (parent.registry.execution_scope if owner else None))
        if fallback:
            payload.update(mode="inline", note=fallback)
    results = payload["results"]
    parent.registry.delegated_calls += sum(entry["api_calls"] for entry in results)
    add_changes(payload, files, before)
    return json.dumps(payload, ensure_ascii=False)


def add_changes(payload, files, before):
    results = payload["results"]
    changed = sorted(str(path) for path, version in files.snapshot().items() if path in before and before[path] != version)
    if changed:
        single = len(results) == 1
        if observer := current_turn.get():
            fields = {"subagent_id": results[0]["subagent_id"]} if single else {}
            observer.tool_event("SubagentFilesChanged", count=len(changed), **fields)
        # 폴더를 공유하므로 어느 자식이 바꿨는지 추정하지 않는다. 단일 위임의 기존 형식은 유지한다.
        target = results[0] if single else payload
        target["stale_paths"] = changed
        target["notice"] = "위임 중 이전에 읽은 파일이 바뀌었습니다. 수정하기 전에 다시 읽으세요."
