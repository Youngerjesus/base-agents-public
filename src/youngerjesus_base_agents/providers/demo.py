"""외부 호출 없이 텍스트 응답과 도구 요청을 재현하는 모델 대역."""

import json
from itertools import takewhile
from pathlib import Path
import tomllib

from ..agent.messages import FileResult, History, Question, ReadFile, TurnError


def direct(history: History) -> str:
    question = next(item for item in reversed(history) if isinstance(item, Question))
    return f"질문을 받았습니다. {question.text}"


def repeat(history: History) -> ReadFile:
    current = takewhile(lambda item: not isinstance(item, Question), reversed(history))
    number = 1 + sum(isinstance(item, FileResult) for item in current)
    return ReadFile(f"read-{number}", Path("pyproject.toml"))


def version(history: History) -> str | ReadFile:
    last = history[-1]
    if not isinstance(last, FileResult):
        return repeat(history)

    try:
        requirement = tomllib.loads(last.content)["project"]["requires-python"]
        if not isinstance(requirement, str) or not requirement.strip():
            raise ValueError("빈 값 또는 잘못된 자료형")
    except (ValueError, KeyError, TypeError) as error:
        raise TurnError(
            f"설정 해석 실패 [{last.call_id}] project.requires-python ({error})"
        ) from error
    return f"project.requires-python = {json.dumps(requirement, ensure_ascii=False)}"


DEMOS = {"direct": direct, "version": version, "repeat": repeat}
