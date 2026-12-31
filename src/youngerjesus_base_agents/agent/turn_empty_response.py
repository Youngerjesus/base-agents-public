"""공개 답이 없는 완료에만 요청 전용 안내를 추가한다."""

from dataclasses import dataclass

from .messages import Question, TurnError


class EmptyResponse(TurnError):
    pass


@dataclass
class RetryHint:
    attempts: int = 0
    repairs: int = 0
    truncations: int = 0
    hint: str = ""

    def rows(self):
        return (Question(self.hint),) if self.hint else ()

    def repair(self, error, policy, observer, *, truncated=False):
        if not policy:
            raise error
        if truncated:
            if self.truncations >= policy.truncated_tool_retries:
                raise TurnError(f"도구 인자 출력 한도 복구 실패 — 재요청 {self.truncations}회 소진") from error
            self.truncations += 1
        else:
            if self.repairs >= policy.tool_repairs:
                raise error
            self.repairs += 1
        self.hint = ("직전 도구 요청이 잘렸거나 형식이 올바르지 않아 묶음 전체를 실행하지 않았다. "
                     "필요한 호출을 명세에 맞춰 완전한 JSON 객체로 새로 작성하라. "
                     "긴 작업은 더 작게 나눠라. 앞서 결과를 받은 작업은 반복하지 마라.")
        if observer:
            observer.emit("ToolCallRepair", truncated=truncated,
                          attempt=self.truncations if truncated else self.repairs)

    def recover(self, error, policy, observer):
        if not policy or self.attempts >= policy.empty_retries:
            raise error
        self.attempts += 1
        self.hint = ("직전 요청의 공개 답변이 비어 있었다. 원래 요청에 답하거나 필요한 도구를 호출하라. "
                     "이미 결과가 있는 작업은 반복하지 마라.")
        if observer:
            observer.emit("EmptyResponseRetry", attempt=self.attempts)
