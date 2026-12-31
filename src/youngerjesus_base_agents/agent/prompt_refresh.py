"""시작·재개·명시적 갱신 시에만 세션 지침을 선택한다."""

from dataclasses import asdict
import json
from pathlib import Path

from ..tools.registry import ToolRegistry
from .prompt_builder import PromptBuilder, Source
from .session_persistence import Conversation
from .system_prompt import SystemPrompt, build_system_prompt


def configure(registry: ToolRegistry, home: Path, limit: int) -> None:
    gate = registry.gate
    if registry.workspace_fd is None or not gate:
        return
    if gate.policy.tools.get("read_file", "allow") != "allow":
        return
    cwd, root = Path.cwd().resolve(), gate.state.root
    start = cwd.relative_to(root) if cwd.is_relative_to(root) else Path(".")
    if any(part.startswith(".") for part in start.parts):
        start = Path(".")
    registry.prompt_builder = PromptBuilder(registry.workspace_fd, home, start, limit, gate.excluded)


def _key(registry: ToolRegistry) -> str:
    builder = registry.prompt_builder
    library = registry.skills
    # 014에서 저장한 지침은 기존 권한과 시작 위치가 같으면 그대로 재개한다.
    # 위임·커널 안내는 tools에만 있다. 도구 추가만으로 기존 세션의 지침과 기억을 다시 읽지 않는다.
    dynamic_tools = {"skills_list", "skill_view", "delegate_task", "read_delegation_result", "read_tool_result",
                     "execute_code"}
    rules = registry.gate.policy.tools if registry.gate else {}
    key = {
        "version": 1,
        "start": str(builder.start) if builder else None,
        "limit": builder.limit if builder else None,
        "tools": [d["name"] for d in registry.definitions if d["name"] not in dynamic_tools],
        "rules": {k: v for k, v in rules.items() if (k not in dynamic_tools or v != "allow")
                  and (k != "skill_manage" or k in registry.registered_names)},
    }
    if registry.memory_store:
        key["memory"] = registry.memory_store.settings.limits
    if library and (library.trusted or library.auto_load or library.disabled):
        key["skills"] = [library.trusted, library.auto_load, library.disabled]
        if library.ledger and library.auto_load:
            key["archived"] = sorted(n for n, s in library.ledger.states().items()
                                     if s["status"] == "archived" and n in library.auto_load)
    return json.dumps(key, sort_keys=True)


def restore(payload: str) -> SystemPrompt:
    try:
        data = json.loads(payload)
        data["sources"] = [Source(**s) for s in data["sources"]]
        prompt = SystemPrompt(**data)
        if (not isinstance(prompt.revision, str) or not prompt.revision
                or not isinstance(prompt.stable, str) or not prompt.stable
                or not isinstance(prompt.context, str) or type(prompt.truncated) is not bool
                or not isinstance(prompt.memory, str) or not isinstance(prompt.skill_index, dict)
                or not all(isinstance(k, str) and isinstance(v, str) for k, v in prompt.skill_index.items())
                or not all(isinstance(v, str) for s in prompt.sources for v in vars(s).values())):
            raise ValueError
        return prompt
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError("세션의 시스템 지침을 복원할 수 없습니다") from error


def activate(registry: ToolRegistry, chat: Conversation | None, *, refresh: bool = False) -> str:
    if registry.skills:
        registry.skills.refresh()
    key = _key(registry)
    if chat and chat.turns and not refresh:
        saved = chat.store.prompt(chat.session_id)
        if saved and saved[0] == key:
            registry.prompt = restore(saved[1])
            return "복원"
    prompt = build_system_prompt(registry, registry.prompt_builder)
    if chat:
        record = (key, json.dumps(asdict(prompt), ensure_ascii=False))
        if chat.turns:
            chat.store.save_prompt(chat.session_id, record)
        else:
            # 세션이 실제로 만들어질 때 첫 질문과 한 트랜잭션으로 기록한다.
            chat.initial_prompt = record
    registry.prompt = prompt
    return "갱신" if refresh else "생성"
