"""Build and inspect agent runs. Use --demo direct for an offline example, --live DIR for paid read-only access, or --workspace DIR to enable editing."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, replace
import os
from pathlib import Path
import sqlite3
import sys
import tomllib
from typing import TextIO
from collections.abc import Callable

from .approval.context import Policy
from .approval.gate import ApprovalGate
from .agent import prompt_refresh
from .agent.agent_init import init_memory
from .agent.skill_utils import trusted_project
from .agent.context_breakdown import ContextLimits
from .agent.context_compressor import CompressionSettings, CompressionSkipped, ContextCompressor
from .agent.context_compressor_summary import demo_summary
from .agent.trajectory import capture_event
from .agent.turn_observer_lifecycle import TurnObserver, observe_turn
from .agent.context_engine import ContextEngine
from .agent.display import format_event
from .agent.messages import DelegationNotice, TurnError
from .agent.session_persistence import Conversation
from .evals.single_run import Task, single_run
from .hermes_cli import approval_transport, experience, review, skills
from .agent.review_signals import ReviewSettings
from .agent.turn_finalizer import TurnFinalizer
from .hermes_cli.prompt_display import report as prompt_report
from .hermes_cli.cli_output import Output, plain
from .hermes_cli.config import apply_workspace_defaults, local_command
from .hermes_cli.cli_session_mixin import COMMANDS, list_sessions, session_command, show_exit_summary, show_history
from .hermes_state import open_session_db
from .persistence.conversation.sessions import Scope
from .providers.demo import DEMOS
from .run_agent import AIAgent
from .tools.builtin.files.tool import file_tools
from .tools.coding_lab import coding_tools
from .tools.delegate_task_tool import register_delegate_task
from .tools.session_search_tool import SearchSettings, register_lab_recovery, register_session_search
from .tools.skills_tool import register_skills
from .tools.todo_tool import register_todos

from .paths import DEFAULT_CONFIG, ROOT, project_version

CONFIG = DEFAULT_CONFIG
ENV_FILE = ROOT / ".env"


def _terminal_ui():
    return os.name == "posix" and sys.stdin.isatty() and sys.stdout.isatty() and os.getenv("TERM") != "dumb"


def ignore_text_trace(line: str) -> None:
    """CLI는 모델과 도구의 기존 문자열 로그 대신 관측자가 발행하는 사건을 표시한다."""


def format_summary(m: dict) -> str:
    score = {None: "미채점", True: "성공", False: "실패"}[m["task_success"]]
    tokens = "미상" if m["input_tokens"] is None else f'{m["input_tokens"]}/{m["output_tokens"]}'
    delegated = f' (자식 {m["subagent_calls"]}회 포함)' if m.get("subagent_calls") else ""
    approvals = ""
    if m.get("approval_requests") or m.get("policy_blocks") or m.get("refused_retries"):
        approvals = (f' · 승인 요청 {m["approval_requests"]}회 · 거부 {m["user_denials"]}회'
                     f' · 차단 {m["policy_blocks"]}회 · 대기 {m["approval_wait_seconds"]:.2f}초')
    cost = ""
    if "estimated_usd" in m:
        cost = " · 비용 미상" if m["estimated_usd"] is None else f' · 추정 비용 ${m["estimated_usd"]:.8f}'
    return (f'요약 — 과제 {score} · 모델 {m["model_calls"]}회{delegated} · 도구 요청 {m["tool_requests"]}회 '
          f'(성공 {m["tool_successes"]}, 실패 {m["tool_failures"]}, 생략 {m["tool_skipped"]}, '
          f'반복 {m["repeated_calls"]}) · 입력/출력 토큰 {tokens} · {m["duration_seconds"]:.2f}초 '
          f'· {m["termination_reason"]}{approvals}{cost}')


@dataclass
class CLI:
    agent: AIAgent
    model: str
    stream: TextIO | None
    show_trace: bool
    conversation: Conversation | None
    page_chars: int
    emit: Output = plain
    prompt_state: str = ""
    finalizer: TurnFinalizer | None = None
    interactive: bool = False
    optimizer_worker: object = None
    auto_improve: bool = False
    streaming: bool = False
    control: object = None
    preview: Callable[[str], None] | None = None
    clarify_reader: Callable[[str], str] | None = None

    def activate(self, conversation: Conversation | None, *, refresh: bool = False) -> None:
        if registry := self.agent.registry:
            registry.cache_scope = conversation.session_id if conversation else ""
            self.prompt_state = prompt_refresh.activate(registry, conversation, refresh=refresh)
            registry.remaining_calls = self.agent.max_model_calls

    @property
    def gate(self):
        return self.agent.registry.gate if self.agent.registry else None

    def event(self, row, request) -> None:
        if self.finalizer and self.interactive:
            self.finalizer.signals.observe(row)
        if not self.show_trace and row["event"] in {"ProviderSwitched", "ApiRetry", "ApprovalResolved"}:
            if row["event"] == "ProviderSwitched":
                text = f'장애 전환 · {row["provider"]}/{row["model"]}'
            elif row["event"] == "ApiRetry":
                text = f'일시 오류 · {row["seconds"]:.1f}초 후 재시도 {row["attempt"]} · 직전 미완성 응답은 폐기합니다.'
            else:
                text = "승인 결과 · " + approval_transport.outcome(row["answer"])
            if self.emit is plain:
                print(text, file=sys.stderr)
            else:
                self.emit("info", text)
        if self.show_trace:
            self.emit("trace", format_event(row, request))
        elif row["event"] == "CompressionMemory" and row["status"] in {"failed", "redacted"}:
            self.emit("error", format_event(row, request))
        if row["event"] in {"LabTests", "LabVerification"} and not self.show_trace and self.emit is not plain:
            self.emit("trace", format_event(row, request))
        if row["event"] == "TodoSnapshot" and self.conversation and (self.show_trace or self.emit is not plain):
            self.emit("trace", self.conversation.todos.render())

    def ask(self, task: Task, *, evaluating: bool = False) -> dict:
        if self.optimizer_worker:
            self.optimizer_worker.ready.clear()
            try:
                return self._ask(task,evaluating=evaluating)
            finally:
                self.optimizer_worker.ready.set()
        return self._ask(task,evaluating=evaluating)

    def _ask(self, task, *, evaluating=False):
        from .agent.turn_api_call import ResponsesModel
        automatic = isinstance(task.question, DelegationNotice)
        agent = self.agent
        shown = ""
        continuing = False

        def preview(delta):
            nonlocal shown
            if self.preview:
                self.preview(delta)
            elif continuing:
                return
            elif delta:
                from .hermes_cli.cli_modern_layout import visible
                shown += delta
                print(visible(delta), end="", flush=True)
            elif shown:
                print(flush=True)

        if self.streaming and not evaluating and isinstance(agent.model, ResponsesModel):
            agent = replace(agent, model=replace(agent.model, preview=preview))
        background = agent.registry.background if agent.registry else None
        if background:
            if automatic:
                agent = replace(agent, max_model_calls=background.budget.available)
            else:
                from .agent.subagents.background import CallBudget
                background.budget = CallBudget(agent.max_model_calls)
        budget = None
        if agent.registry and agent.registry.run_settings:
            from .agent.iteration_budget import RunBudget
            if not automatic:
                budget = RunBudget(agent.max_model_calls, agent.registry.run_settings.run_budget_seconds,
                                   caps=agent.registry.tool_caps or {})
                if background:
                    background.budget.run = budget
            else:
                budget = background.budget.run
            agent.registry.run_budget = budget
        if self.finalizer:
            self.finalizer.review.cancel()
        if self.finalizer and self.interactive and not evaluating:
            self.finalizer.signals.begin_turn(automatic=automatic)
        store = None if evaluating or automatic else experience.store_for(self)
        events = []

        def observe(row, request):
            if store:
                events.append(capture_event(self.agent.registry.skills, row))
            nonlocal shown, continuing
            if row["event"] == "ResponseContinuation":
                continuing = True
            if row["event"] == "MainResponseSuperseded":
                continuing = False
            if row["event"] == "StreamStarted" and not continuing:
                shown = ""
            self.event(row, request)

        try:
            result = single_run(agent, task, self.model, self.stream, conversation=self.conversation,
                                on_event=observe, control=self.control)
        finally:
            if agent.registry:
                agent.registry.run_budget = None
                agent.registry.budget_notice = ""
            if store and events and events[-1]["event"] in ("TurnCompleted", "TurnFailed"):
                store.record(self.conversation.session_id, task.question, events)
        if background and background.budget.run.limit != sys.maxsize:
            background.budget.available -= result.metrics["model_calls"]
        if self.agent.registry:
            self.agent.registry.remaining_calls = self.agent.max_model_calls
        if result.error is not None:
            self.emit("error", f"종료 — {result.error}")
            if self.conversation and self.conversation.store.scope.backend in {"lab", "workspace", "terminal"}:
                self.emit("info", "이번 턴의 TODO 변경은 취소했습니다. 이미 저장된 파일은 유지됩니다.")
        else:
            assert result.answer is not None
            if continuing and shown and result.answer.startswith(shown):
                shown_tail = result.answer[len(shown):]
                if shown_tail:
                    self.emit("answer", shown_tail)
            elif result.answer != shown:
                self.emit("answer", f"답변 — {result.answer}" if self.show_trace else result.answer)
        if evaluating or self.show_trace:
            self.emit("meta", format_summary(result.metrics))
        if (self.interactive and self.conversation and not automatic and not evaluating
                and not result.error and isinstance(agent.model, ResponsesModel) and budget):
            from .agent.micro_compaction import after_turn
            try:
                after_turn(self, budget)
            except (TurnError, ValueError, RuntimeError) as error:
                self.emit("error", f"턴 종료 후 압축 실패 · {error}")
        if self.finalizer and self.interactive and not evaluating and not result.error:
            try:
                self.finalizer.after_answer(self.conversation)
            except (OSError, ValueError, RuntimeError) as error:
                self.emit("error", f"백그라운드 검토 시작 실패 · {error}")
        return result.metrics

    def compress(self, engine: ContextEngine) -> int:
        assert self.conversation is not None and engine.compressor
        observer = TurnObserver(self.stream, self.event)
        observer.emit("TurnStarted", model=self.model, provider=getattr(self.agent.model, "provider", "demo"), session_id=self.conversation.session_id,
                      max_model_calls=self.agent.max_model_calls, purpose="compress")
        with observe_turn(observer):
            try:
                from .agent.context_compressor_sampling import SummaryBudget
                from .agent.iteration_budget import RunBudget
                registry = engine.registry
                previous = registry.run_budget if registry else None
                if registry and registry.run_settings:
                    registry.run_budget = RunBudget(self.agent.max_model_calls, registry.run_settings.run_budget_seconds)
                try:
                    from .agent.transcript import main_run
                    with main_run(self.conversation, observer, "compress"):
                        result = engine.compress(number=SummaryBudget(1, self.agent.max_model_calls))
                finally:
                    if registry:
                        registry.run_budget = previous
            except TurnError as error:
                observer.reason = "compression_failed"
                self.emit("error", f"압축 실패 — {error}")
            except KeyboardInterrupt:
                observer.reason = "interrupted"
                raise
            else:
                if isinstance(result, CompressionSkipped):
                    observer.reason = "compression_skipped"
                    budget = engine.limits.budget
                    self.emit("info", (
                        "압축 생략 — 가장 짧은 요약으로도 입력이 줄지 않습니다. 요약 모델 호출 0회\n"
                        f"압축 대상 {result.middle_tokens:,} 토큰 · 요약 형식과 검색 안내 {result.fixed_tokens:,} 토큰\n"
                        f"현재 입력 {result.before:,} / {budget:,} 토큰 ({result.before / budget:.1%})"
                        f" · 압축 후 최소 {result.minimum:,} 토큰 (추정)"
                    ))
                elif result is None:
                    observer.reason = "nothing_to_compress"
                    self.emit("info", "새로 요약할 중간 턴이 없습니다. 보호한 앞뒤 대화를 유지합니다.")
                else:
                    observer.reason = "compressed"
                    self.emit("info", f"압축 완료 · 입력 추정 {result[0]:,} → {result[1]:,} 토큰")
            finally:
                metrics = observer.finish(None)
                if metrics["model_calls"]:
                    self.conversation.last_usage = observer.last_usage
                if self.show_trace:
                    self.emit("meta", format_summary(metrics))

        return int(observer.reason == "compression_failed")

    def evaluate(self, task: Task, runs: int) -> int:
        calls = passed = graded = 0
        for number in range(1, runs + 1):
            print(f"평가 {number}/{runs}")
            metrics = self.ask(task, evaluating=True)
            calls += metrics["model_calls"]
            passed += metrics["task_success"] is True
            graded += metrics["task_success"] is not None
        rate = f"{passed / graded:.1%}" if graded else "미채점"
        print(f"평가 결과 — 전체 {runs} · 채점 {graded} · 성공 {passed} · 성공률 {rate} "
              f"· 평균 모델 호출 {calls / runs:.2f}회")
        return int(passed != graded)

    def command(self, line: str) -> int:
        if self.agent.registry and self.agent.registry.skills:
            self.agent.registry.skills.refresh()
        engine = self.agent.context
        assert engine is not None and self.conversation is not None
        from .hermes_cli import curator
        if getattr(self.agent.model, "provider", "openai") != "openai" and (
            review.is_experiment(line.split()) or line.split()[:2] in (
                ["/curator", "consolidate"], ["/benchmark", "generate"], ["/experience", "analyze"],
                ["/improve", "run"])
        ):
            self.emit("error", "이 유료 실험은 가격표와 Responses 전용 평가 설정이 있는 OpenAI 경로가 필요합니다")
            return 1
        if line in {"/config", "/tools"}:
            from .hermes_cli.config import describe
            self.emit("info", describe(self, line))
            return 0
        if line.split()[0] == "/memory":
            from .hermes_cli import write_approval_commands
            return write_approval_commands.command(self, line.split()[1:])
        if line.split()[0] == "/improve":
            from .hermes_cli import improvement
            return improvement.command(self,line.split())
        if line.split()[0] == "/benchmark":
            from .hermes_cli import benchmark
            return benchmark.command(self, line)
        if curator.handles(line.split()):
            return curator.command(self, line.split())
        if line.split()[0] == "/experience":
            return experience.command(self, line)
        if line == "/skills":
            self.emit("info", skills.report(self.agent.registry))
        elif line.split()[0] in {"/skills", "/refine", "/review"}:
            return review.command(self, line)
        elif line in ("/permissions", "/yolo"):
            gate = self.gate
            if not gate:
                self.emit("info", "오프라인 데모 · 실제 도구 승인 없음")
                return 0
            if line == "/yolo":
                gate.state.yolo = not gate.state.yolo
            self.emit("info", self.permissions())
        elif line.split() in (["/prompt"], ["/prompt", "refresh"]):
            registry = self.agent.registry
            if not registry:
                self.emit("info", "오프라인 데모 · 모델에 보내는 시스템 지침 없음")
                return 0
            if len(line.split()) == 2:
                self.activate(self.conversation, refresh=True)
            self.emit("info", prompt_report(registry, self.conversation.context(), self.prompt_state))
        elif line.split()[0] == "/agents":
            from .hermes_cli.cli_process_notifications import agents_command
            return agents_command(self, line.split(maxsplit=3)[1:])
        elif line == "/context":
            self.emit("info", engine.report())
        elif line == "/compress":
            return self.compress(engine)
        else:
            previous = self.conversation
            selected = session_command(line, previous, self.page_chars, self.emit)
            if selected is not previous:
                if self.agent.registry and self.agent.registry.background:
                    self.agent.registry.background.reset()
                if self.agent.registry and self.agent.registry.kernel:
                    self.agent.registry.kernel.close()
                if self.finalizer:
                    self.finalizer.switch_session(selected)
                self.activate(selected)
                if self.gate:
                    self.gate.reset()
                if engine.prepared:
                    engine.prepared.discard()
                engine.cache = None
                selected.configure_compression(engine.compressor.settings)
                engine.session = self.conversation = selected
        return 0

    def permissions(self):
        gate = self.gate
        backend = self.conversation.store.scope.backend
        rows = ["권한 · " + ("YOLO (일반 확인 생략)" if gate.state.yolo else "manual"),
                f"작업 폴더 · {gate.state.root}",
                "셸 · " + ("macOS 격리 · 네트워크 차단" if backend == "terminal" else "비활성"),
                "프로젝트 스킬 · " + ("신뢰" if gate.protect_skills else "신뢰 안 함"),
                "유료 자동 평가 · " + ("켜짐" if self.auto_improve else "꺼짐"),
                f"세션 승인 · {len(gate.state.grants)}건",
                "보호 파일 · " + ", ".join(gate.policy.protected_files)]
        for name in self.agent.registry.registered_names:
            rule = gate.policy.rule(name)
            if name == "execute_code" and rule != "deny":
                rule += " (격리 Python · 읽기·검색 RPC)"
            if name == "session_search" and not self.agent.registry.cross_session and rule != "deny":
                rule += " (압축 후)"
            if name == "memory" and (gate.memory.enabled or rule == "ask"):
                rule = "직접 승인 · 확인 불가 시 대기"
            if name == "skill_manage" and rule != "deny":
                rule = "매번 직접 승인 · 프로젝트 skills/"
            rows.append(f"  {name} · {rule}")
        rows.append(f"셸 금지 패턴 · {len(gate.policy.deny)}개")
        return "\n".join(rows)

    def submit(self, line: str) -> dict | None:
        registry = self.agent.registry
        if registry and registry.skills and (name := skills.command_name(line)):
            registry.skills.requested = name
            return self.ask(Task(line))
        if line.startswith("/"):
            self.command(line)
            return None
        return self.ask(Task(line))

    def run(self, question: str | None) -> int:
        self.interactive = question is None
        if question is not None:
            words = question.split(maxsplit=1)
            if skills.command_name(question):
                if not self.agent.registry or not self.agent.registry.skills:
                    self.emit("error", "현재 모드 또는 읽기 정책에서 스킬을 사용할 수 없습니다.")
                    return 1
                metrics = self.submit(question.strip())
                return int(metrics["termination_reason"] != "final_answer")
            if words and words[0] == "/refine":
                code = self.command(question.strip())
                if not code:
                    worker = self.finalizer.review
                    worker.thread.join()
                    if self.optimizer_worker:
                        self.optimizer_worker.wait()
                    return int(worker.status not in {"no_change", "proposed"})
                return code
            if words and words[0] in {"/config", "/tools", "/memory", "/improve", "/benchmark", "/curator", "/experience", "/skills", "/review", "/prompt", "/agents", "/context", "/compress", "/search", "/search-page", "/todo", "/permissions", "/yolo"}:
                return self.command(question.strip())
            return int(self.ask(Task(question))["termination_reason"] != "final_answer")
        assert self.conversation is not None
        if _terminal_ui():
            from .hermes_cli.cli_tui_mixin import run_terminal

            return run_terminal(self, project_version())
        show_history(self.conversation)
        print("질문을 입력하세요. " + COMMANDS)
        while True:
            try:
                question = input("질문 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if question in {"/exit", "/quit", "exit", "quit"}:
                return 0
            if question:
                self.submit(question)


def live_agent(stack: ExitStack, root: Path, model: str, limit: int,
               *, gate: ApprovalGate, writable: bool = False, terminal: dict | None = None,
               lab: dict | None = None, effort: str | None = None, local: bool = False,
               experiment: bool = False, config=None) -> AIAgent:
    from .agent.agent_init_fallback import init_routes
    from .agent.turn_api_call import ResponsesModel

    if not isinstance(model, str) or not model.strip():
        raise TurnError("openai.model 설정이 필요합니다")
    if lab:
        registry = stack.enter_context(coding_tools(root, lab))
        registry.gate = gate
    else:
        registry = stack.enter_context(file_tools(root, writable=writable, excluded=gate.excluded, gate=gate))
    if terminal is not None:
        from .tools.terminal_tool import register_terminal

        jobs = register_terminal(registry, root, terminal)
        stack.callback(jobs.close)
    route, *backups = init_routes(stack, config or {}, ENV_FILE, model, effort, local)
    label = "OpenAI" if route.provider == "openai" else route.provider
    if backups and not local:
        print("장애 시 전송 대상 · " + " → ".join(f"{r.provider}/{r.model}" for r in backups), file=sys.stderr)
    notice = "실습 코드와 검사 결과" if lab else "읽기·검색 결과"
    if writable:
        notice = "읽기·검색·쓰기·부분 수정 결과"
    if terminal is not None:
        notice += " 및 격리 명령·Python 실행 결과"
    if experiment:
        print(f"{label} {model} · 유료 스킬 실험 · 과제, 대상 스킬과 연결 자료, 실습 도구 결과와 "
              "개발 실패 기록을 전송합니다.", file=sys.stderr, flush=True)
    elif not local:
        extra = "" if lab else " 프로필·프로젝트 지침과 스킬 목록 및 선택한 자료도 전송합니다."
        print(f"{label} {model} · 유료 호출 · 질문과 이전 대화, {root.resolve()} 안의 {notice}를 전송합니다."
              f"{extra} 수동·자동 요약도 과금됩니다.", file=sys.stderr, flush=True)
    provider = ResponsesModel(route.client, model, registry, ignore_text_trace, effort,
                              provider=route.provider, fallbacks=tuple(backups))
    return AIAgent(provider, limit, ignore_text_trace, registry)


def main(argv: list[str] | None = None) -> int:
    from .agent.iteration_budget import RunSettings, UNLIMITED
    parser = argparse.ArgumentParser(prog="agents", description=__doc__)
    parser.add_argument("--effort", "--reasoning-effort", dest="reasoning_effort",
                        choices=("low", "medium", "high", "xhigh", "max"),
                        help="Reasoning effort for the selected model")
    parser.add_argument("--project-name", help="Project name for sessions, memory and transcripts")
    parser.add_argument("--provider", help="Model provider for this run")
    parser.add_argument("--model", help="Model to use with the selected provider")
    parser.add_argument("--run-budget", type=float, help="Time budget in seconds")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chat", action="store_true",
                      help="Start paid read-only chat in the current directory. Local trace files are excluded from tools.")
    mode.add_argument("--demo", choices=DEMOS,
                      help="Run a deterministic offline demo without an API key")
    mode.add_argument("--live", type=Path, metavar="DIR",
                      help="Allow read-only file access and paid model requests")
    mode.add_argument("--workspace", type=Path, metavar="DIR", help="Enable editing and paid model requests in DIR")
    mode.add_argument("--coding-lab", type=Path, metavar="DIR", help="Edit and test the JavaScript coding lab")
    parser.add_argument("--trust-project-skills", action=argparse.BooleanOptionalAction,
                        help="Trust project skills for this run (off by default)")
    parser.add_argument("--auto-improve", action=argparse.BooleanOptionalAction, help="Enable paid automatic skill evaluation (requires --terminal and --trust-project-skills)")
    parser.add_argument("--optimizer", choices=["sequential","gepa"], help="Search method for skill evaluation")
    parser.add_argument("--terminal", action=argparse.BooleanOptionalAction, help="Enable sandboxed commands in a workspace (macOS only)")
    parser.add_argument("--yolo", action="store_true", help="Skip routine approvals only. Protected files, ask rules and denials still apply.")
    sessions = parser.add_mutually_exclusive_group()
    sessions.add_argument("--resume", metavar="ID", help="Resume a session in the same mode, model and directory")
    sessions.add_argument("--continue", "-c", dest="latest", action="store_true", help="Resume the last session")
    sessions.add_argument("--list-sessions", action="store_true", help="List sessions for this model and directory")
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction, help="Stream answers in the interactive terminal")
    parser.add_argument("--trace", action="store_true", help="Show events and a turn summary")
    parser.add_argument("--trace-file", type=Path, metavar="FILE", help="Write turn events to a new JSONL file")
    parser.add_argument("--eval", type=Path, metavar="TASK.toml", help="Evaluate a TOML task offline by default. Use --live for paid requests.")
    parser.add_argument("--runs", type=int, metavar="COUNT", help="Evaluation repetitions (default 1)")
    parser.add_argument("question", nargs="?", help="Question to ask in the selected mode")
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    args.provided = {k for k, v in vars(args).items() if v is not None}
    if args.eval and args.chat:
        parser.error("Use --live DIR for paid evaluations or --demo for offline evaluations.")
    if args.eval and (args.coding_lab or args.workspace):
        parser.error("쓰기 모드에서는 --eval을 사용할 수 없습니다")
    if args.eval and (args.resume is not None or args.latest or args.list_sessions):
        parser.error("평가에서는 세션 옵션을 사용할 수 없습니다")
    if args.list_sessions and (args.question is not None or args.trace or args.trace_file):
        parser.error("세션 목록에는 질문이나 추적 옵션을 사용할 수 없습니다")
    if args.eval and args.question is not None:
        parser.error("--eval과 질문 인자를 함께 사용할 수 없습니다")
    if args.runs is not None and (not args.eval or args.runs < 1):
        parser.error("--runs는 --eval과 함께 양의 정수로 지정하세요")
    # 반복 평가는 명시적으로 --live를 지정할 때만 유료다.
    if args.eval and not args.live and not args.demo:
        args.demo = "version"
    try:
        config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
        sources = config.copy()  # 제공자 선택이 보정한 값과 파일에 있던 값을 구분한다.
        defaults = config if CONFIG == DEFAULT_CONFIG else tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        cli_config = config.get("cli", {})
        if not isinstance(cli_config, dict):
            raise ValueError("cli 설정은 표여야 합니다")
        explicit_auto = args.auto_improve is True
        apply_workspace_defaults(parser, args, defaults["cli"] | cli_config)
        if not any((args.demo, args.chat, args.live, args.workspace, args.coding_lab)):
            parser.error("Choose --demo direct for offline use, --live DIR for read-only access, "
                         "or --workspace DIR to allow editing. Live modes incur model charges.")
        ephemeral = os.name != "posix"
        if ephemeral and not args.demo:
            parser.error("File-backed modes require macOS or Linux. On Windows, use --demo direct or WSL.")
        if ephemeral and (args.resume or args.latest or args.list_sessions):
            parser.error("Windows demos run in memory and cannot reopen saved sessions. Use WSL for persistence.")
        policy = Policy.load(defaults["approvals"], config.get("approvals", {}))
        if args.auto_improve and any(policy.tools.get(t) == "deny" for t in ("skill_view", "skill_manage")):
            if explicit_auto:
                raise ValueError("--auto-improve에 필요한 스킬 권한이 차단됐습니다")
            args.auto_improve = False
            print("스킬 권한이 차단되어 유료 자동 평가를 끕니다.", file=sys.stderr)
        lab = (defaults["coding_lab"] | config.get("coding_lab", {})) if args.coding_lab else None
        workspace = (defaults["workspace"] | config.get("workspace", {})) if args.workspace else None
        limit = workspace.get("max_model_calls", UNLIMITED) if workspace else (lab or config)["max_model_calls"]
        run_settings = RunSettings.load(config.get("agent", {}) if workspace else {}, args.run_budget)
        if type(limit) is not int or limit < 1:
            raise ValueError("max_model_calls는 양의 정수여야 합니다.")
        with ExitStack() as stack:
            provider = workspace or lab or config.get("openai", {})
            if args.demo:
                if args.provider or args.model or args.reasoning_effort:
                    raise ValueError("Offline demos do not accept provider, model or effort options")
                model = f"demo:{args.demo}"
            else:
                from .agent.agent_init_fallback import select_route
                primary, model, effort = select_route(config, defaults, args, provider)
                if primary != "openai" and args.auto_improve:
                    if explicit_auto:
                        raise ValueError("유료 스킬 평가에는 가격이 등록된 OpenAI 모델이 필요합니다")
                    print("별도 유료 스킬 평가의 가격을 확인할 수 없어 자동 평가를 끕니다.", file=sys.stderr)
                    args.auto_improve = False
            backend = "demo" if args.demo else ("lab" if lab else "live")
            if workspace:
                backend = "terminal" if args.terminal else "workspace"
            root = (args.workspace or args.coding_lab or args.live or Path.cwd()).resolve()
            from .paths import cli_home
            database = cli_home(root, args.project_name) / "state.db"
            # 도구는 숨김 폴더에 들어갈 수 없다. 홈에서 실행해도 기본 DB는 격리된다.
            db_path = database.resolve()
            if not args.demo and db_path.is_relative_to(root):
                if args.terminal:
                    raise ValueError("터미널 작업 폴더 밖에 세션 DB를 두세요")
                if not any(name.startswith(".") for name in db_path.relative_to(root).parts):
                    raise ValueError("세션 DB는 읽기·검색 폴더 밖이나 숨김 폴더에 두세요")
            if args.live or lab or workspace:
                # 평가 정답과 이전 세션의 원문을 파일 도구로 읽지 못하도록 분리한다.
                for path in (args.eval, args.trace_file):
                    if path and path.resolve().is_relative_to(root):
                        raise ValueError("과제와 기록 파일은 실습 폴더 밖에 두세요")
            task = Task.load(args.eval) if args.eval else None
            conversation = None
            if not task:
                routing = config.get("routing", {})
                if not isinstance(routing, dict):
                    raise ValueError("routing 설정을 확인하세요")
                primary = "openai" if args.demo else routing.get("primary", "openai")
                scope = Scope(backend, model if primary == "openai" else f"{primary}/{model}", str(root))
                store = stack.enter_context(open_session_db(None if ephemeral else database, scope))
                store.profile = None if ephemeral else database.parent.resolve()
                store.explicit_project = args.project_name
                store.explicit_effort = args.reasoning_effort
                store.explicit_route = primary != "openai" or args.model is not None or args.provider is not None
                if args.list_sessions:
                    list_sessions(store)
                    return 0
                if args.resume is not None or args.latest:
                    conversation = Conversation.resume(store, args.resume)
                else:
                    conversation = Conversation(store)
            stream = None
            if args.trace_file:
                if args.trace_file.resolve().is_relative_to((database.parent / "memories").resolve()):
                    raise ValueError("프로필 기억 폴더 밖에 추적 파일을 두세요")
                stream = stack.enter_context(open(
                    args.trace_file, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600),
                ))
            if conversation and args.question and args.question.strip() == "/todo":
                plain("info", conversation.todos.render())
                if not ephemeral:
                    show_exit_summary(conversation, trust_project=args.trust_project_skills,
                                      auto_improve=args.auto_improve)
                return 0
            if args.demo:
                agent = AIAgent(DEMOS[args.demo], limit, ignore_text_trace)
            else:
                terminal = (defaults["terminal"] | config.get("terminal", {})) if args.terminal else None
                gate = ApprovalGate(root, policy, approval_transport.ask_line,
                                    excluded=os.fstat(stream.fileno()) if stream else None)
                skills_config = config.get("skills", {})
                if not isinstance(skills_config, dict):
                    raise ValueError("skills 설정은 표여야 합니다")
                skills_config = skills_config.copy()
                if args.trust_project_skills is False:
                    skills_config["trusted_project_dirs"] = []
                interval = skills_config.pop("creation_nudge_interval", defaults["skills"]["creation_nudge_interval"])
                try:
                    review_settings = ReviewSettings(interval=interval, **(
                        defaults["background_review"] | config.get("background_review", {})))
                except TypeError as error:
                    raise ValueError("background_review 설정을 확인하세요") from error
                # 터미널은 015 목록을 만들기 전에 시작하므로 같은 신뢰 규칙을 먼저 적용한다.
                gate.protect_skills = trusted_project(root, skills_config.get("trusted_project_dirs", [])) \
                    or bool(args.trust_project_skills)
                if args.yolo:
                    gate.state.yolo = True
                if gate.state.yolo:
                    print("YOLO · 일반 확인만 생략합니다. 명시적 승인과 차단은 유지됩니다.", file=sys.stderr)
                words = args.question.split() if args.question else []
                experiment = review.is_experiment(words)
                local = local_command(words)
                agent = live_agent(stack, args.workspace or args.coding_lab or args.live or root, model, limit,
                                   gate=gate, writable=bool(workspace), terminal=terminal, lab=lab,
                                   effort=effort,
                                   experiment=experiment,
                                   local=local, config=config)
            try:
                from .tools.results import BudgetConfig, ResultBudget
                configured = config.get("tool_budget", {})
                budget = BudgetConfig(**(defaults["tool_budget"] | configured))
                limits = ContextLimits(**(defaults["context"] | config.get("context", {})))
                from .agent.model_metadata import ModelBudgets
                profiles = defaults["context_models"] | config.get("context_models", {})
                budgets = ModelBudgets.load(limits, profiles)
                limits = budgets.select(getattr(agent.model, "provider", "demo"), model)
                compression = defaults["compression"] | config.get("compression", {})
                if "threshold" in config.get("compression", {}) and "small_floor" not in config["compression"]:
                    compression["small_floor"] = 0
                settings = CompressionSettings(**compression)
                page_chars = (defaults["recovery"] | config.get("recovery", {}))["page_chars"]
            except TypeError as error:
                raise ValueError("context, compression, recovery, tool_budget 설정 항목을 확인하세요") from error
            if agent.registry and not lab:
                agent.registry.run_settings = run_settings
                execution = config.get("tool_execution", {})
                if not isinstance(execution, dict):
                    raise ValueError("tool_execution 설정은 표여야 합니다")
                workers = (defaults["tool_execution"] | execution)["max_workers"]
                if type(workers) is not int or workers < 1:
                    raise ValueError("tool_execution.max_workers는 양의 정수여야 합니다")
                agent.registry.parallel_workers = workers
                from .agent.tool_guardrails import ProgressGuard
                agent.registry.loop_settings = defaults["loop_guardrails"] | config.get("loop_guardrails", {})
                ProgressGuard(**agent.registry.loop_settings)
            if not args.demo:
                from .agent.retry_utils import RetryPolicy
                try:
                    retry = RetryPolicy(**(defaults["api"] | config.get("api", {})))
                except TypeError as error:
                    raise ValueError("api 설정을 확인하세요") from error
                from .agent.usage_pricing import rates
                agent = replace(agent, model=replace(agent.model, retry=retry, prices=rates(config, defaults)))
            summary = demo_summary if args.demo else agent.model.summarize
            if conversation:
                conversation.configure_compression(settings)
            engine = ContextEngine(limits, agent.registry, conversation, ContextCompressor(settings, summary), budgets=budgets)
            if settings.prepare_ahead and not settings.micro_compact and not settings.checkpoint_required and conversation:
                from .agent.prepared_compaction import PreparedCompaction
                engine.prepared = PreparedCompaction()
                stack.callback(engine.prepared.close)
            agent = replace(agent, context=engine, max_identical_failures=config.get('max_identical_failures'))
            if type(page_chars) is not int or page_chars < 1:
                raise ValueError("recovery.page_chars는 양의 정수여야 합니다")
            if agent.registry and conversation:
                if lab:
                    register_lab_recovery(agent.registry, lambda: engine.session, page_chars)
                else:
                    try:
                        search = SearchSettings(**(defaults["session_search"] | config.get("session_search", {})))
                    except TypeError as error:
                        raise ValueError("session_search 설정 항목을 확인하세요") from error
                    ResultBudget(engine, budget, page_chars)
                    if workspace:
                        from .agent.web_search_registry import WebProviders, WebSettings
                        from .tools.web_tools import register_web
                        from .tools.toolsets import TOOLSETS
                        try:
                            web = WebSettings(**(defaults["web"] | config.get("web", {})))
                        except TypeError as error:
                            raise ValueError("web 설정을 확인하세요") from error
                        register_web(agent.registry, WebProviders(web, database.parent, ENV_FILE), TOOLSETS["web"])
                        if not local and not experiment and any(policy.rule(t) != "deny" for t in TOOLSETS["web"]):
                            print("공개 웹 요청을 보낼 수 있는 업체 · " + ", ".join(web.allowed), file=sys.stderr)
                    register_session_search(agent.registry, lambda: engine.session, search)
                    if policy.tools.get("session_search") != "deny" and not local and not experiment:
                        print("세션 검색 · 같은 모드·모델·작업 폴더의 이전 대화 발췌를 모델에 전송할 수 있습니다.",
                              file=sys.stderr)
                register_todos(agent.registry, lambda: engine.session)
            cli = CLI(agent, model, stream, args.trace, conversation, page_chars)
            if (agent.registry and conversation and not lab and not experiment
                    and sys.stdin.isatty() and (sys.stderr.isatty() or args.question is None and _terminal_ui())):
                from .hermes_cli.clarify_transport import ask, read_line
                from .tools.clarify_tool import register_clarify
                register_clarify(agent.registry, lambda form: ask(form, cli.clarify_reader or read_line),
                                 settings=config.get("clarify", {}))
            if agent.registry:
                from .hermes_cli.config import effective
                agent.registry.limits = budget
                agent.registry.model_limits = limits
                if not lab:
                    from .tools.deferral import Discovery
                    try:
                        agent.registry.discovery = Discovery(**(defaults["tools"]["tool_search"] |
                            config.get("tools", {}).get("tool_search", {})))
                    except (TypeError, AttributeError) as error:
                        raise ValueError("tools.tool_search 설정을 확인하세요") from error
                cli.effective = effective(sources, defaults, args, agent, backend, model, run_settings, settings)
            cli.streaming = args.stream if args.stream is not None else args.question is None and _terminal_ui()
            cli.optimizer = args.optimizer or "sequential"
            cli.near_duplicate = (defaults["benchmark"] | config.get("benchmark", {}))["near_duplicate"]
            if agent.registry:
                if not isinstance(config.get("prompt", {}), dict):
                    raise ValueError("prompt 설정은 표여야 합니다")
                prompt_config = defaults["prompt"] | config.get("prompt", {})
                prompt_refresh.configure(agent.registry, database.parent, prompt_config["max_chars"])
                if conversation and not lab:
                    register_skills(agent.registry, skills_config, trust_project=gate.protect_skills)
                    from .hermes_cli import curator
                    curator.configure(cli, defaults["curator"] | config.get("curator", {}),
                                      defaults["skill_evaluation"] | config.get("skill_evaluation", {}), words)
                if workspace and conversation:
                    if terminal is not None and policy.tools.get("terminal") != "deny":
                        from .tools.code_execution_tool import register_code_execution
                        options = config.get("code_execution", {})
                        if not isinstance(options, dict):
                            raise ValueError("code_execution 설정은 표여야 합니다")
                        kernel = register_code_execution(agent.registry, defaults["code_execution"] | options)
                        stack.callback(kernel.close)
                        if agent.registry.skills and policy.rule("execute_code") != "deny":
                            agent.registry.skills.tools.add("execute_code")
                    delegation = config.get("delegation", {})
                    if not isinstance(delegation, dict):
                        raise ValueError("delegation 설정은 표여야 합니다")
                    base = defaults["delegation"]
                    if primary != "openai":
                        base = base | {"profiles": {}, "allowed_models": []}
                    cli.child_settings = base | delegation
                    register_delegate_task(agent, cli.child_settings, terminal,
                                           database.parent, page_chars, args.question is None and _terminal_ui())
                    if agent.registry.background:
                        stack.callback(agent.registry.background.close)
                    if policy.tools.get("delegate_task") != "deny" and not local and not experiment:
                        print("작업 위임 · 기본 폴더는 공유합니다. 독립 Git 작업 공간도 같은 턴의 유료 호출 한도를 씁니다.", file=sys.stderr)
                    memory_interval, engine.memory_provider = init_memory(
                        agent.registry, conversation.store.db, database.parent, config.get("memory", {}), defaults["memory"]
                    )
                    review_settings = replace(review_settings, memory_interval=memory_interval)
                    if agent.registry.memory_store and not local and not experiment:
                        print("프로필 기억 · 같은 프로필의 작업 폴더 간 공유하며 모델에 전송합니다. "
                              "쓰기 승인 설정은 /memory approval로 확인하세요.", file=sys.stderr)
                cli.activate(conversation)
                if workspace:
                    review.configure(cli, database, review_settings)
                    from .hermes_cli import improvement
                    cli.auto_improve = args.auto_improve
                    improvement.configure(cli, defaults["optimization"] | config.get("optimization", {}),
                                          cli.auto_improve and not local, args.optimizer or "gepa")
                    if cli.optimizer_worker and args.question is None:
                        cli.optimizer_worker.start()
                    if cli.finalizer and args.question is None:
                        print(review.notice(cli), file=sys.stderr)
            if task:
                return cli.evaluate(task, args.runs or 1)
            try:
                return cli.run(args.question)
            except KeyboardInterrupt:
                print("실행을 중단했습니다.", file=sys.stderr)
                return 130
            finally:
                if agent.registry and agent.registry.background:
                    agent.registry.background.reset()
                if cli.finalizer:
                    cli.finalizer.review.cancel()
                if cli.optimizer_worker:
                    cli.optimizer_worker.close()
                if cli.conversation is not None and not ephemeral:
                    sys.stdout.flush()
                    show_exit_summary(cli.conversation, trust_project=args.trust_project_skills,
                                      auto_improve=cli.auto_improve)
    except (OSError, ValueError, KeyError, TurnError, sqlite3.Error) as error:
        print(f"종료 — {error}", file=sys.stderr)
        return 1
