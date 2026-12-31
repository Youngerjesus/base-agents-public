"""평가와 후보 생성을 같은 장부에 기록한다. 최종 시험을 별도로 예약한다."""

from dataclasses import dataclass, field
import json
import math
from time import monotonic

from openai import OpenAIError


class BudgetStop(ValueError):
    pass


@dataclass
class Budget:
    client: object
    settings: dict
    model: str
    reserved_calls: int
    started: float = field(default_factory=monotonic)
    final: bool = False
    ledger: list = field(default_factory=list)
    spent: float = 0.0
    purpose: str = ""
    checkpoint: object = None

    def __post_init__(self):
        s = self.settings
        for key in ("max_candidates", "max_stagnant", "max_model_calls", "max_output_tokens", "max_duration_seconds"):
            if type(s[key]) is not int or s[key] < 1:
                raise ValueError(f"양의 정수가 필요합니다 · {key}")
        price = s["prices"].get(self.model)
        if not price:
            raise ValueError("평가 모델의 단가를 설정하세요")
        self.input_price, self.output_price = price["input_per_million"], price["output_per_million"]
        for x in (self.input_price, self.output_price, s["max_cost_usd"], s["final_reserve_fraction"]):
            if type(x) not in (float, int) or not math.isfinite(x) or x <= 0:
                raise ValueError("단가·예산 설정 오류")
        if s["final_reserve_fraction"] >= 1:
            raise ValueError("최종 시험 예약 비율은 0과 1 사이여야 합니다")

    @property
    def fraction(self):
        return 1 if self.final else 1 - self.settings["final_reserve_fraction"]

    def remaining(self):
        if self.checkpoint:
            self.checkpoint(self)
        left = self.settings["max_duration_seconds"] * self.fraction - (monotonic() - self.started)
        if left <= 0:
            raise BudgetStop("time_limit")
        return left

    @property
    def responses(self):
        return self

    def create(self, **request):
        s = self.settings
        if len(self.ledger) >= s["max_model_calls"] - (0 if self.final else self.reserved_calls):
            raise BudgetStop("call_limit")
        if request["model"] != self.model:
            raise ValueError("평가 도중 모델 변경")
        request["max_output_tokens"] = min(s["max_output_tokens"], request.get("max_output_tokens", s["max_output_tokens"]))
        # 다음 요청은 UTF-8 길이와 최대 출력으로 넉넉히 추산한다. 청구 내역은 공급자만 확정한다.
        size = len(json.dumps(request, ensure_ascii=False).encode())
        upper = (size * self.input_price + request["max_output_tokens"] * self.output_price) / 1e6
        if self.spent + upper > s["max_cost_usd"] * self.fraction:
            raise BudgetStop("cost_limit")
        timeout = self.remaining()
        row = dict(purpose=self.purpose, input_tokens=None, output_tokens=None, estimated_usd=None)
        self.ledger.append(row)
        try:
            result = self.client.responses.create(**request, timeout=timeout)
        except OpenAIError as exc:
            self.remaining()
            raise ValueError(f"평가 모델 호출 오류 · {type(exc).__name__}") from exc
        usage = result.usage
        if not usage:
            raise ValueError("평가 모델의 사용량 누락")
        cost = (usage.input_tokens * self.input_price + usage.output_tokens * self.output_price) / 1e6
        self.spent += cost
        row.update(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, estimated_usd=cost)
        self.remaining()
        if self.spent > s["max_cost_usd"] * self.fraction:
            raise BudgetStop("cost_limit")
        return result
