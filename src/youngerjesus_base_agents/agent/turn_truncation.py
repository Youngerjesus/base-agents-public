"""출력 한도에서 끊긴 공개 답변만 이어받는다. 임시 행은 세션에 저장하지 않는다."""

from dataclasses import dataclass

from .messages import Answer, Question, TurnError


class OutputLimit(TurnError):
    def __init__(self, text, *, tools=False, codex=False):
        super().__init__("모델 출력 잘림")
        self.codex = codex
        self.text = text
        self.tools = tools


@dataclass
class Continuation:
    text: str = ""
    attempts: int = 0
    cap: int = 0

    def boost(self, policy, observer, ceiling):
        measured = observer.last_usage[1] if observer and observer.last_usage else 0
        previous = self.cap or policy.initial_output_tokens or measured or policy.output_step_tokens
        self.cap = min(ceiling, 2 * previous)
        if observer:
            observer.emit("OutputBudgetChanged", previous=previous, tokens=self.cap, ceiling=ceiling)

    def request(self, model, limits):
        from dataclasses import replace
        from .turn_api_call import ResponsesModel
        if not isinstance(model, ResponsesModel) or not model.retry or not limits:
            return model
        cap = self.cap or model.retry.initial_output_tokens
        return replace(model, output_cap=min(cap, limits.output_reserve)) if cap else model

    def resume(self, error, policy, observer):
        if error.tools or not policy or (not error.text.strip() and not error.codex):
            raise error
        limit = policy.codex_continuations if error.codex else policy.continuations
        if self.attempts >= limit:
            raise TurnError(f"출력 한도 복구 실패 — 이어쓰기 {limit}회 소진") from error
        self.text += error.text
        self.attempts += 1
        if observer:
            observer.emit("ResponseContinuation", attempt=self.attempts, chars=len(self.text),
                          route="codex" if error.codex else "text")

    def rows(self):
        if not self.text:
            if self.attempts:
                return (Question("공개 답변이 생성되기 전에 출력이 끊겼다. 핵심 답변을 간결하게 완성하라."),)
            return ()
        return (Answer(self.text), Question(
            "출력 한도에서 끊겼다. 위 답변의 마지막 문자 바로 다음부터 나머지만 출력하라. "
            "한 줄 중간이면 그 줄을 이어 쓰고 필요하면 줄바꿈으로 시작하라. 앞부분 반복, 설명 및 도구 호출 금지."))

    def finish(self, reply):
        if not self.text:
            return reply
        if not isinstance(reply, str):
            raise TurnError("이어쓰기 도중 도구를 요청해 실행하지 않았습니다")
        return self.text + reply
