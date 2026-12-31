"""실행 모드를 먼저 정하고 작업 모드에만 기본 권한을 적용한다."""

from pathlib import Path


def apply_workspace_defaults(parser, args, settings):
    if not isinstance(settings, dict) or any(type(v) is not bool for v in settings.values()):
        raise ValueError("cli 설정은 true 또는 false로 지정하세요")
    if (
        not any((args.workspace, args.live, args.coding_lab, args.chat, args.demo, args.eval))
        and settings["current_workspace"]
    ):
        args.workspace = Path.cwd()
    if args.terminal is None:
        args.terminal = bool(args.workspace) and settings["terminal"]
    if args.terminal and not args.workspace:
        parser.error("--terminal은 작업 폴더에서만 사용할 수 있습니다")
    if args.trust_project_skills is None and args.workspace and settings["trust_project_skills"]:
        args.trust_project_skills = True
    if args.auto_improve is None:
        args.auto_improve = bool(args.terminal and args.trust_project_skills and settings["auto_improve"])
    if args.auto_improve and not (args.terminal and args.trust_project_skills):
        parser.error("--auto-improve에는 격리 터미널과 프로젝트 스킬 신뢰가 필요합니다")


def local_command(words):
    """단발성 조회는 시작할 때 워커나 모델을 만들지 않는다."""
    if not words:
        return False
    remote = {
        "/improve": {"run"},
        "/skills": {"evaluate", "optimize"},
        "/experience": {"analyze"},
        "/benchmark": {"generate"},
        "/curator": {"consolidate"},
        "/agents": set(),
        "/permissions": set(),
        "/config": set(),
        "/tools": set(),
        "/memory": set(),
        "/prompt": set(),
        "/review": set(),
        "/context": set(),
        "/search": set(),
        "/search-page": set(),
    }
    return words[0] in remote and (len(words) == 1 or words[1] not in remote[words[0]])


def effective(config, defaults, args, agent, backend, model, run, compression):
    from ..agent.iteration_budget import public_limit

    caps = defaults["loop_caps"] | config.get("loop_caps", {})
    if any(type(n) is not int or n < 0 for n in caps.values()):
        raise ValueError("loop_caps의 값은 0 이상의 정수입니다")
    if args.question and caps["oneshot_max_children"]:
        caps["max_subagents"] = min(caps["max_subagents"] or caps["oneshot_max_children"],
                                    caps["oneshot_max_children"])
    agent.registry.tool_caps = caps
    limits = agent.context.limits
    values = {
        "mode": backend, "provider": agent.model.provider, "model": model,
        "reasoning_effort": agent.model.reasoning_effort, "terminal": bool(args.terminal),
        "trust_project_skills": bool(args.trust_project_skills), "auto_improve": bool(args.auto_improve),
        "max_model_calls": public_limit(agent.max_model_calls) or "unlimited",
        "max_turns": public_limit(run.max_turns) or "unlimited",
        "run_budget_seconds": run.run_budget_seconds, "context.window": limits.window,
        "context.output_reserve": limits.output_reserve, "compression.trigger_tokens": compression.trigger(limits),
        "compression.prepare_ahead": compression.prepare_ahead,
        "compression.prepare_band": compression.prepare_band,
        "compression.micro_compact": compression.micro_compact,
        "max_identical_failures": config.get("max_identical_failures", defaults["max_identical_failures"]),
        "tool_execution.max_workers": agent.registry.parallel_workers,
        **{f"loop_caps.{k}": v for k, v in caps.items()},
    }
    for group in ("loop_guardrails", "tool_budget", "api", "delegation", "terminal", "code_execution", "memory"):
        if group in ("terminal", "code_execution") and not args.terminal:
            continue
        if group in ("delegation", "memory") and not args.workspace:
            continue
        for key, value in (defaults[group] | config.get(group, {})).items():
            if type(value) in (int, float, bool) or key == "max_iterations":
                values[f"{group}.{key}"] = value
    if agent.registry.web:
        from ..agent.web_search_provider import WebError
        for op in ("search", "extract"):
            try:
                values[f"web.{op}_backend"] = agent.registry.web.primary(op).label
            except WebError:
                values[f"web.{op}_backend"] = "미설정"
    if agent.registry.discovery:
        values["tools.tool_search.enabled"] = agent.registry.discovery.enabled
    route = agent.model.provider
    mode = "workspace" if args.workspace else "coding_lab" if args.coding_lab else "openai"
    model_sources = config.get("providers", {}).get(route, {})
    if route == "openai":
        model_sources = config.get(mode, {}) | model_sources
    groups = {
        "provider": (config.get("routing", {}), "primary"),
        "model": (model_sources, "model"),
        "reasoning_effort": (model_sources, "reasoning_effort"),
        "max_model_calls": (config.get(mode, {}) if mode != "openai" else config, "max_model_calls"),
        "max_turns": (config.get("agent", {}) if args.workspace else {}, "max_turns"),
        "run_budget_seconds": (config.get("agent", {}) if args.workspace else {}, "run_budget_seconds"),
        "tools.tool_search.enabled": (config.get("tools", {}).get("tool_search", {}), "enabled"),
    }
    for key in ("terminal", "trust_project_skills", "auto_improve"):
        groups[key] = (config.get("cli", {}), key)
    origins = {}
    for name in values:
        group, _, key = name.partition(".")
        source, key = groups.get(name, (config.get(group, {}), key) if key else (config, name))
        if name in args.provided or name == "run_budget_seconds" and "run_budget" in args.provided:
            origins[name] = "CLI"
        elif (name in {"mode", "compression.trigger_tokens", "loop_caps.max_subagents"}
              or name in {"terminal", "trust_project_skills", "auto_improve"} and
              (not args.workspace or source.get(key, values[name]) != values[name])):
            origins[name] = "실행 모드·계산"
        elif name.startswith("context.") and key in config.get("context_models", {}).get(
                f"{route}/{model}", config.get("context_models", {}).get(model, {})):
            origins[name] = "모델별 설정 파일"
        elif key in source or group == "web" and "backend" in source:
            origins[name] = "설정 파일"
        else:
            origins[name] = "제공자·모드 기본값"
    return {k: f"{v} · {origins[k]}" for k, v in values.items()}


def describe(cli, command):
    registry = cli.agent.registry
    if not registry:
        return "오프라인 데모 · 실시간 모델과 도구 없음"
    if command == "/config":
        return "\n".join(["현재 적용값 · 기본 설정 → 설정 파일 → 실행 옵션·모드",
                          *(f"{key} = {value}" for key, value in cli.effective.items()),
                          "approvals.mode = " + ("yolo" if cli.gate.state.yolo else "manual")])
    from ..agent.turn_request_assembly import exposure
    from ..tools.toolsets import KNOWN
    direct, deferred = exposure(cli.conversation.context(), registry)
    visible = {d["name"] for d in direct}
    registered = set(registry.registered_names)
    lines = [f"등록 {len(registered)} · 직접 공개 {len(visible)} · 지연 공개 {len(deferred)}"]
    for name in sorted(KNOWN - {"process"}):
        if name in visible:
            state = "직접 공개"
        elif name in deferred:
            state = "지연 공개"
        elif registry.gate.policy.rule(name) == "deny":
            state = "정책 차단"
        elif name not in registered:
            state = "실습 전용" if name == "run_tests" else "현재 모드 미등록"
        elif name.startswith("read_"):
            state = "보관된 결과 없음"
        elif name.startswith("skill"):
            state = "사용 가능한 스킬 없음"
        elif name == "delegate_task":
            state = "위임 잔여 한도 없음"
        else:
            state = "현재 문맥에서 비활성"
        lines.append(f"{name} · {state}")
    from ..agent.subagents.toolsets import resolve_child_tools
    from ..tools.code_execution_rpc import available
    enabled = visible | set(deferred)
    child = set()
    if "delegate_task" in enabled:
        child = resolve_child_tools(registry, cli.child_settings["toolsets"]) & enabled
        if "terminal" not in child:
            child.discard("process_manage")
    rpc = available(registry) if "execute_code" in enabled else []
    lines.append("일반 자식 후보 · " + (", ".join(sorted(child)) or "없음"))
    lines.append("Python RPC 후보 · " + (", ".join(rpc) or "없음"))
    lines.append("원본 전용 예시 · browser_exec")
    return "\n".join(lines)
