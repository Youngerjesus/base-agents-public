"""대화형 터미널의 입력과 화면 수명. 턴과 세션 처리는 기존 CLI가 맡는다."""

from contextlib import contextmanager
import signal
from threading import get_ident
import termios
from typing import TYPE_CHECKING

from prompt_toolkit import Application
from prompt_toolkit.application import get_app
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Dimension, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.processors import AfterInput, ConditionalProcessor
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.widgets import TextArea

from ..agent.interrupt_control import TurnControl
from .turn_input import TurnInput
from ..agent.display import format_event
from ..agent.messages import Question
from .cli_process_notifications import deliver
from .cli_modern_layout import STYLE, Transcript, hints, status, turn_footer, visible
from .cli_session_mixin import show_turns
from .approval_transport import ask_screen

if TYPE_CHECKING:
    from ..cli import CLI


@contextmanager
def interruptible_turn(app: Application):
    """동기 모델 요청 중에도 Ctrl+C가 키 입력 대기열에 갇히지 않게 한다."""
    try:
        fd = app.input.fileno()
        saved = termios.tcgetattr(fd)
    except (NotImplementedError, termios.error):
        yield
        return
    mode = saved.copy()
    mode[3] |= termios.ISIG
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        termios.tcsetattr(fd, termios.TCSANOW, mode)
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        termios.tcsetattr(fd, termios.TCSANOW, saved)


def run_terminal(cli: "CLI", version: str) -> int:
    assert cli.conversation is not None
    scope = cli.conversation.store.scope
    transcript = Transcript(scope, version)
    transcript.append("meta", f"세션 {cli.conversation.session_id}")
    if scope.backend in {"workspace", "terminal"}:
        trust = "신뢰" if cli.gate.protect_skills else "신뢰 안 함"
        auto = "켜짐" if cli.auto_improve else "꺼짐"
        transcript.append("meta", f"프로젝트 스킬 {trust} · 유료 자동 평가 {auto} · /permissions")
    if cli.finalizer:
        from .review import notice
        transcript.append("meta", notice(cli))
    show_turns(cli.conversation, transcript.append)
    keys = KeyBindings()
    busy = False

    def past_questions():
        return [turn[0].text for turn in cli.conversation.turns.values() if type(turn[0]) is Question]

    history = past_questions()
    position = len(history)
    draft = Document()

    asking = False

    def placeholder():
        if asking:
            return [("class:muted", "답변 입력 · Enter 제출 · /cancel 취소")]
        return [("class:muted", "처리 중… /steer 지시 · /stop · Ctrl+C" if busy else "Base Agent에게 질문하세요")]

    editor = TextArea(
        prompt=[("class:title", "› ")], style="class:composer",
        height=lambda: Dimension(min=1, max=max(1, get_app().output.get_size().rows // 3)),
        dont_extend_height=True,
        input_processors=[ConditionalProcessor(AfterInput(placeholder), Condition(lambda: not editor.text))],
    )

    def status_line():
        yolo = bool(cli.gate and cli.gate.state.yolo)
        label = [("class:error", "  YOLO")] if yolo else []
        return label + status(scope, len(cli.conversation.turns), get_app().output.get_size().columns - (6 if yolo else 0))

    def tasks():
        store = cli.conversation.todos
        active = next((t["content"] for t in store.items if t["status"] == "in_progress"), "")
        return [("class:path", "  " + store.progress()), ("class:muted", "  " + visible(active).replace("\n", " "))]

    def padding():
        return Window(height=lambda: int(get_app().output.get_size().rows >= 8), style="class:composer")

    layout = Layout(HSplit([
        Window(transcript, height=Dimension(min=1), style="class:transcript"),
        padding(), editor, padding(),
        Window(FormattedTextControl(tasks), height=lambda: int(bool(cli.conversation.todos.items))),
        Window(FormattedTextControl(status_line), height=1),
        Window(FormattedTextControl(lambda: hints(get_app().output.get_size().columns)), height=1),
    ]), focused_element=editor)
    app = Application(layout=layout, key_bindings=keys, style=STYLE, full_screen=True,
                      color_depth=ColorDepth.TRUE_COLOR)

    ui_thread = get_ident()

    def notify(kind, text):
        if not app.is_done:
            transcript.append(kind, text)
            app.invalidate()

    def emit(kind: str, text: str):
        if get_ident() != ui_thread:
            loop = app.loop
            if loop and not loop.is_closed():
                loop.call_soon_threadsafe(notify, kind, text)
            return
        transcript.append(kind, text)
        if kind == "trace":
            app._redraw()  # 동기 호출 사이에도 사건을 바로 보인다.

    # 입력을 한꺼번에 받아도 다음 키 전에 직전 질문을 찾을 수 있어야 한다.
    @keys.add("up")
    @keys.add("down")
    def recall(event):
        nonlocal position, draft
        up = event.key_sequence[0].key == Keys.Up
        doc = editor.document
        if up and doc.cursor_position_row:
            editor.buffer.cursor_up()
        elif not up and doc.cursor_position_row < doc.line_count - 1:
            editor.buffer.cursor_down()
        else:
            if position == len(history):
                draft = doc
            position = min(len(history), max(0, position + (-1 if up else 1)))
            editor.document = draft if position == len(history) else Document(history[position])

    @keys.add("pageup")
    @keys.add("pagedown")
    def scroll(event):
        transcript.page(1 if event.key_sequence[0].key == Keys.PageUp else -1)

    @keys.add("c-c")
    @keys.add("c-d")
    def close(event):
        if not event.app.is_done:
            event.app.exit(result=0)

    @keys.add("escape", "enter")
    def newline(event):
        editor.buffer.insert_text("\n")

    manager = cli.agent.registry.background if cli.agent.registry else None

    def run_turn(run):
        nonlocal busy
        busy = True
        keys_in_turn = TurnInput(app)

        def read():
            commands = keys_in_turn.read()
            for command in commands:
                transcript.append("question", command)
            return commands

        cli.control = TurnControl(read)
        try:
            app._redraw()
            with interruptible_turn(app):
                metrics = run()
            if metrics:
                transcript.append("meta", "\n" + turn_footer(metrics["duration_seconds"]))
        except KeyboardInterrupt:
            transcript.append("error", "현재 턴 중단 · 완료된 파일 변경은 유지됩니다.")
        except Exception as error:
            app.exit(exception=error)
        finally:
            if cli.control.pending:
                transcript.append("error", "전달하지 못한 추가 지시가 있습니다.")
            cli.control = None
            keys_in_turn.restore()
            busy = False
            app.invalidate()

    @keys.add("enter")
    def submit(event):
        nonlocal history, position
        if app.is_done:
            return
        line = editor.text.strip()
        if line in {"/exit", "/quit", "exit", "quit"}:
            event.app.exit(result=0)
            return
        editor.buffer.reset()
        position = len(history)
        if not line:
            return
        transcript.append("question", line)
        current = cli.conversation
        run_turn(lambda: cli.submit(line))
        if cli.conversation is not current:
            history = past_questions()
        else:
            history.append(line)
        position = len(history)

    def process_completion():
        if not app.is_done and (job := manager.take(cli.conversation.session_id)):
            run_turn(lambda: deliver(cli, job))

    def display_child(row, request):
        def render():
            if row["turn_id"] in manager.jobs:
                if cli.show_trace:
                    notify("trace", format_event(row, request))
                elif row["event"] in {"SubagentStarted", "SubagentFinished", "SubagentEvent", "SubagentResumeScheduled"}:
                    from ..agent.subagents.live_log import describe
                    detail = describe(row.get("child", row))
                    if detail:
                        notify("meta", f'자식 {row["subagent_id"]} · {detail}')
        loop = app.loop
        if loop and not loop.is_closed():
            loop.call_soon_threadsafe(render)

    def wake():
        # 현재 턴의 동기 키 처리기가 반환되어야 이 콜백이 실행된다.
        loop = app.loop
        if loop and not loop.is_closed() and app.context is not None:
            loop.call_soon_threadsafe(process_completion, context=app.context.copy())

    if manager:
        manager.wake = wake
        manager.display = display_child
        transcript.append("meta", "백그라운드 위임 · /agents 진행 · /agents log 기록 · 완료 시 자동으로 이어서 답변")

    def preview(delta):
        transcript.preview = transcript.preview + delta if delta else ""
        if delta:
            app._redraw()

    from .clarify_transport import read_screen

    def read_answer(prompt):
        nonlocal asking
        asking = True
        try:
            return read_screen(prompt, app, transcript, editor)
        finally:
            asking = False

    cli.clarify_reader = read_answer
    cli.preview = preview
    previous = cli.emit
    cli.emit = emit
    if cli.gate:
        previous_prompt = cli.gate.prompt
        cli.gate.prompt = lambda request: ask_screen(request, app, transcript)
    try:
        return app.run(handle_sigint=False)
    finally:
        if manager:
            manager.wake = manager.display = None
        if cli.finalizer:
            cli.finalizer.review.cancel()
        cli.clarify_reader = None
        cli.preview = None
        cli.emit = previous
        if cli.gate:
            cli.gate.prompt = previous_prompt
