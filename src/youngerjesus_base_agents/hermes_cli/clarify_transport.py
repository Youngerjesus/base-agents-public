"""Use the active terminal for answers, independently of command approval."""

import select
import sys

from .cli_modern_layout import visible


def _answer(text, choices, multi):
    if not text:
        return None
    if not choices:
        return text
    if text.startswith("="):
        return text[1:].strip()
    parts = [s.strip() for s in text.split(",")]
    if not all(s.isdecimal() for s in parts):
        return text
    options = {str(i): label for i, label in enumerate(choices, 1)}
    if (not multi and len(parts) != 1) or any(s not in options for s in parts):
        raise ValueError("표시된 번호를 골라 주세요. 숫자를 직접 쓰려면 앞에 =를 붙이세요.")
    return [options[s] for s in dict.fromkeys(parts)] if multi else options[parts[0]]


def ask(questions, read):
    answers = {}
    for item in questions:
        choices = item["choices"] or []
        lines = ["확인 · " + item["question"]]
        for index, label in enumerate(choices, 1):
            mark = " (추천)" if index == 1 and len(choices) > 1 else ""
            lines.append(f"  {index}. {label}{mark}")
        hint = "답변 입력"
        if choices:
            hint = ("번호 여러 개는 쉼표로 구분" if item["multi_select"] else "번호 하나") + " · 직접 입력은 =답변"
        lines.append(hint + " · 빈 줄은 건너뛰기 · /cancel 취소 · 답변은 모델에 전송됩니다")
        prompt = visible("\n".join(lines))
        while True:
            try:
                text = read(prompt).strip()
            except EOFError:
                return {"outcome": "undelivered", "answers": answers, "notice": "Input closed"}
            if text == "/cancel":
                return {"outcome": "cancelled", "answers": answers, "notice": "User cancelled"}
            try:
                answers[item["qid"]] = _answer(text, choices, item["multi_select"])
                break
            except ValueError as error:
                prompt = str(error)
    return {"outcome": "submitted", "answers": answers}


def read_line(prompt):
    print(prompt, file=sys.stderr, flush=True)
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line


def read_screen(prompt, app, transcript, editor):
    from prompt_toolkit.keys import Keys

    transcript.append("info", prompt)
    saved = editor.document
    editor.buffer.reset()
    try:
        while True:
            app._redraw()
            select.select([app.input.fileno()], [], [])
            keys = app.input.read_keys()
            if app.input.closed:
                raise EOFError
            for key in keys:
                if key.key in (Keys.ControlD, Keys.ControlC):
                    return "/cancel"
                if key.key == Keys.Enter:
                    return editor.text
                if key.key in (Keys.PageUp, Keys.PageDown):
                    transcript.page(1 if key.key == Keys.PageUp else -1)
                elif key.key == Keys.Backspace:
                    editor.buffer.delete_before_cursor()
                elif key.key == Keys.Left:
                    editor.buffer.cursor_left()
                elif key.key == Keys.Right:
                    editor.buffer.cursor_right()
                elif key.key == Keys.BracketedPaste or len(key.key) == 1 and key.key.isprintable():
                    editor.buffer.insert_text(visible(key.data))
    finally:
        editor.document = saved
        app._redraw()
