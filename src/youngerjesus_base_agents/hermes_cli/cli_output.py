"""줄 단위 출력과 대화 화면에서 공유하는 메시지 종류."""

from collections.abc import Callable
import sys

type Output = Callable[[str, str], None]


def plain(kind: str, text: str) -> None:
    prefix = {"question": "질문 — ", "history_answer": "답변 — "}.get(kind, "")
    print(prefix + text, file=sys.stderr if kind == "error" else sys.stdout, flush=kind == "trace")
