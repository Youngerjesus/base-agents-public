"""현재 터미널만 승인에 사용한다. 파이프로 들어온 다음 질문은 답으로 읽지 않는다."""

import os
import select
import sys
from time import monotonic

from ..approval.prompt import Answer, Request

if os.name == "posix":
    import termios
else:
    termios = None


def outcome(answer: Answer) -> str:
    return {Answer.ONCE: "한 번 허용", Answer.SESSION: "세션 허용", Answer.DENY: "거부",
            Answer.TIMEOUT: "시간 초과", Answer.UNAVAILABLE: "대화형 승인 불가",
            Answer.CANCELLED: "취소"}[answer]


def _choice(text: str, request: Request) -> Answer:
    if text == "1":
        return Answer.ONCE
    if text == "2" and request.session_allowed:
        return Answer.SESSION
    return Answer.DENY


def ask_line(request: Request) -> Answer:
    if termios is None or not (sys.stdin.isatty() and sys.stderr.isatty()):
        return Answer.UNAVAILABLE
    fd = sys.stdin.fileno()
    termios.tcflush(fd, termios.TCIFLUSH)
    print(request.render(), file=sys.stderr, flush=True)
    if not select.select([fd], [], [], request.timeout)[0]:
        termios.tcflush(fd, termios.TCIFLUSH)
        return Answer.TIMEOUT
    return _choice(sys.stdin.readline().strip(), request)


def ask_screen(request: Request, app, transcript) -> Answer:
    """동기 턴이 소유한 입력에서 승인 키와 스크롤만 받는다."""
    if termios is None:
        return Answer.UNAVAILABLE
    from prompt_toolkit.keys import Keys

    fd = app.input.fileno()
    if os.isatty(fd):
        termios.tcflush(fd, termios.TCIFLUSH)
    transcript.append("approval", request.render())
    app._redraw()
    deadline = monotonic() + request.timeout
    choice = ""
    while True:
        remaining = deadline - monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            return Answer.TIMEOUT
        keys = app.input.read_keys()
        if app.input.closed:
            return Answer.UNAVAILABLE
        for key in keys:
            if key.key in (Keys.ControlC, Keys.ControlD, Keys.Escape):
                return Answer.CANCELLED
            if key.key in (Keys.PageUp, Keys.PageDown):
                transcript.page(1 if key.key == Keys.PageUp else -1)
                app._redraw()
            elif key.key == Keys.Enter:
                return _choice(choice, request)
            elif key.key in ("1", "2", "3"):
                choice = key.key
                selection = outcome(_choice(choice, request))
                transcript.append("meta", f"선택 {choice} · {selection} · Enter로 확정")
                app._redraw()
            else:
                choice = ""
