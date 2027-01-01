"""자식의 마지막 텍스트를 로컬 스키마와 대조한다."""

from dataclasses import dataclass, field
import json

from jsonschema import Draft202012Validator, SchemaError

from ...tools.registry import InvalidToolArguments
from ..messages import Question, TurnError


def _local(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"$ref", "$dynamicRef", "$recursiveRef"}:
                raise ValueError
            _local(value)
    elif isinstance(node, list):
        for value in node:
            _local(value)


def coerce(raw):
    if raw is None:
        return None
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(data, dict):
            raise ValueError
        _local(data)
        Draft202012Validator.check_schema(data)
        return data
    except (ValueError, TypeError, SchemaError, RecursionError) as error:
        raise InvalidToolArguments("output_schema는 참조 없는 JSON Schema 객체여야 합니다") from error


def invalid_number(value):
    raise ValueError


@dataclass
class OutputContract:
    schema: dict
    max_retries: int
    retries: int = 0
    valid: bool = False
    errors: list = field(default_factory=list)

    def instruction(self):
        return "최종 답변은 코드 블록 없이 다음 JSON Schema에 맞는 JSON 하나만 출력하라.\n" + json.dumps(
            self.schema, ensure_ascii=False)

    def check(self, text, observer, remaining):
        try:
            value = json.loads(text, parse_constant=invalid_number)
            self.errors = sorted({e.validator for e in Draft202012Validator(self.schema).iter_errors(value)})
        except (ValueError, RecursionError):
            self.errors = ["invalid_json"]
        self.valid = not self.errors
        from ..transcript import record
        record("Validation", draft=text, accepted=self.valid, reason=self.errors)
        if observer:
            observer.emit("SubagentSchemaChecked", valid=self.valid, retries=self.retries)
        if self.valid:
            return None
        if remaining <= 0 or self.retries >= self.max_retries:
            if observer:
                observer.reason = "invalid_output"
            raise TurnError("자식의 최종 결과가 지정한 형식과 다릅니다")
        self.retries += 1
        return Question(f"직전 답변의 형식 오류 {', '.join(self.errors)}. 기존 도구 결과를 사용해 고쳐라.\n"
                        + self.instruction())
