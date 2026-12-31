"""대화 원문은 그대로 두고 터미널 셀 너비에 맞춰 표시한다."""

from datetime import datetime
from pathlib import Path
import re

from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from ..persistence.conversation.sessions import Scope

STYLE = Style.from_dict({
    "": "bg:#282c34 #f5f6f8",
    "transcript": "bg:#282c34",
    "brand": "#61afff",
    "title": "bold #ffffff",
    "muted": "#a4a7ad",
    "permission": "bold #c498cc",
    "question": "bg:#4a4d54 #ffffff",
    "composer": "bg:#40444c #ffffff",
    "model": "#f3dfb2",
    "path": "#a3df9b",
    "error": "#ff9393",
})

type Row = list[tuple[str, str]]


def visible(text: str) -> str:
    # 파일·답변에 들어 있는 터미널 제어 문자는 명령으로 실행되지 않게 한다.
    return re.sub(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]", "�", text.expandtabs(4))


def workspace(scope: Scope) -> str:
    root = Path(scope.workspace)
    home = Path.home()
    return visible(str(Path("~") / root.relative_to(home) if root.is_relative_to(home) else root)).replace("\n", "�")


def fit(text: str, width: int) -> str:
    """한 줄 상태 표시에서만 긴 경로의 앞부분을 접는다."""
    if get_cwidth(text) <= width:
        return text
    used = 1
    for index in range(len(text) - 1, -1, -1):
        used += get_cwidth(text[index])
        if used > width:
            return "…" + text[index + 1:]
    return text


def status(scope: Scope, turns: int, width: int) -> Row:
    model = "  " + visible(scope.model)
    count = f" · {turns}턴"
    space = width - get_cwidth(model + count + " · ")
    row = [("class:model", model)]
    if space > 1:
        row.extend([("class:muted", " · "), ("class:path", fit(workspace(scope), space))])
    return row + [("class:muted", count)]


def hints(width: int) -> Row:
    left = [("class:title", "  ↑ ↓"), ("class:muted", " 이전 입력 · "),
            ("class:title", "/help"), ("class:muted", " 명령어")]
    right = [("class:title", "PgUp PgDn"), ("class:muted", " 스크롤 · "),
             ("class:title", "Ctrl+D"), ("class:muted", " 종료  ")]
    for first, last in [(left, right), (left, right[2:]), (left[2:], right[2:])]:
        gap = width - sum(get_cwidth(text) for _, text in first + last)
        if gap >= 2:
            return first + [("", " " * gap)] + last
    return left[2:]


def banner(scope: Scope, version: str, width: int) -> list[Row]:
    live = scope.backend != "demo"
    permission = "읽기 · 검색" if live else "오프라인 데모"
    if scope.backend == "lab":
        permission = "실습 파일 2개 편집 · 지정 검사"
    if scope.backend == "workspace":
        permission = "읽기 · 검색 · 쓰기 · 부분 수정"
    if scope.backend == "terminal":
        permission = "파일 읽기·편집 · 격리 명령 실행"
    lines = [
        [("class:brand", "  >_ "), ("class:title", "Base Agent"), ("class:muted", f" (v{version})")],
        [("class:muted", "     " + fit(workspace(scope), width - 5))],
        [("class:muted", "  permissions: "), ("class:permission", permission)],
    ]
    if scope.backend == "lab":
        lines.extend(rows("meta", "OpenAI 유료 · 질문, 대화, 실습 코드와 검사 결과 전송 · 요약도 과금", width))
    elif scope.backend == "terminal":
        lines.extend(rows("meta", "OpenAI 유료 · 대화, 지침, 파일·명령 결과 전송 · 작업 폴더 변경 가능", width))
    elif scope.backend == "workspace":
        lines.extend(rows("meta", "OpenAI 유료 · 대화, 지침, 파일 도구 결과 전송 · 저장 즉시 적용", width))
    elif live:
        lines.extend(rows("meta", "OpenAI 유료 · 질문, 이전 대화, 읽기·검색 결과 전송 · 지침 포함 · 요약도 과금", width))
    return lines


def turn_footer(seconds: float) -> str:
    duration = f"{seconds:.1f}s" if seconds >= 0.1 else "<0.1s"
    return f"Worked for {duration} · {datetime.now():%H:%M}"


def rows(kind: str, text: str, width: int) -> list[Row]:
    question = kind == "question"
    style = {"question": "class:question", "error": "class:error",
             "approval": "class:permission", "meta": "class:muted", "trace": "class:muted"}.get(kind, "")
    prefix = {"question": "› ", "answer": "• ", "history_answer": "• ", "error": "! "}.get(kind, "  ")
    pad = [(style, " " * width)]
    result = [[], pad] if question else ([] if kind in {"meta", "trace"} else [[]])
    for line in visible(text).split("\n"):
        start = cells = 0
        for index, char in enumerate(line):
            size = get_cwidth(char)
            if cells and cells + size > width - 2:
                result.append([(style, prefix + line[start:index] + " " * (width - 2 - cells))])
                prefix, cells, start = "  ", 0, index
            cells += size
        tail = " " * (width - 2 - cells) if question else ""
        result.append([(style, prefix + line[start:] + tail)])
        prefix = "  "
    if question:
        result.append(pad)
    return result


class Transcript(UIControl):
    """하단에서부터의 스크롤 위치를 보존하고 폭이 바뀌면 원문에서 다시 접는다."""

    def __init__(self, scope: Scope, version: str):
        self.scope = scope
        self.version = version
        self.messages: list[tuple[str, str]] = []
        self.lines: list[Row] = []
        self.preview = ""
        self.width = self.height = self.offset = 0

    def append(self, kind: str, text: str) -> None:
        self.messages.append((kind, text))
        if self.width:
            self.lines.extend(rows(kind, text, self.width))
        self.offset = 0

    def page(self, direction: int) -> None:
        self.offset += direction * max(1, self.height - 1)

    def create_content(self, width: int, height: int) -> UIContent:
        if width != self.width:
            self.width = width
            self.lines = banner(self.scope, self.version, width)
            for kind, text in self.messages:
                self.lines.extend(rows(kind, text, width))
        self.height = height
        lines = self.lines
        if self.preview:
            lines = lines + list(rows("answer", self.preview, width))
        bottom = max(0, len(lines) - height)
        self.offset = max(0, min(self.offset, bottom))
        top = bottom - self.offset
        return UIContent(get_line=lambda i: lines[top + i],
                         line_count=min(len(lines), height), show_cursor=False)
