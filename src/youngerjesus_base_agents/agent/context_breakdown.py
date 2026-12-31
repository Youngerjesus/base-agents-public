"""대화 원문을 출력하지 않고 요청 구성 요소의 크기를 로컬에서 추정한다."""

from dataclasses import asdict, dataclass
import json

from ..tools.registry import ToolRegistry
from .messages import Answer, FileResult, History, Question, ReadFile, Summary, ToolCall, ToolResult
from .subdirectory_hints import tool_output
from .system_prompt import instructions
from .turn_request_assembly import active_tools


@dataclass(frozen=True)
class ContextLimits:
    window: int
    output_reserve: int
    bytes_per_token: int = 3

    def estimate(self, value):
        from .model_metadata import rough
        if self.bytes_per_token == 3:
            return estimate(value)
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return rough(text, self.bytes_per_token)

    def __post_init__(self):
        if type(self.bytes_per_token) is not int or self.bytes_per_token < 1:
            raise ValueError("bytes_per_token은 양의 정수여야 합니다")
        if (type(self.window) is not int or type(self.output_reserve) is not int
                or not 0 < self.output_reserve < self.window):
            raise ValueError("context 설정은 0 < output_reserve < window인 정수여야 합니다")

    @property
    def budget(self) -> int:
        return self.window - self.output_reserve


def estimate(value: object) -> int:
    """한국어와 영문이 섞인 실습용 근사치. 제공자의 실제 usage는 별도로 유지한다."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return (len(text.encode("utf-8")) + 2) // 3


def breakdown(history: History, registry: ToolRegistry | None, estimate=estimate) -> dict[str, int]:
    counts = {"시스템": estimate(instructions(registry, history)) if registry else 0,
              "도구 정의": estimate(active_tools(history, registry)) if registry else 0,
              "질문": 0, "답변": 0, "도구 호출": 0, "도구 결과": 0, "요약": 0}
    if registry and (note := registry.reminder(history)):
        counts["작업 상태"] = estimate({"role": "assistant", "content": note})
    if registry and registry.loop_notice:
        counts["반복 안내"] = estimate({"role": "developer", "content": registry.loop_notice})
    for item in history:
        if isinstance(item, Question):
            counts["질문"] += sum(estimate(row) for row in item.api_rows())
        elif isinstance(item, Answer):
            counts["답변"] += estimate({"role": "assistant", "content": item.text})
        elif isinstance(item, Summary):
            counts["요약"] += estimate({"role": "assistant", "content": item.content})
        elif isinstance(item, ToolCall) and not item.batch_index:
            counts["도구 호출"] += sum(map(estimate, item.output_items)) or estimate(asdict(item))
        elif isinstance(item, ReadFile):
            counts["도구 호출"] += estimate({"call_id": item.call_id, "path": str(item.path)})
        elif isinstance(item, (FileResult, ToolResult)):
            output = tool_output(item, registry) if isinstance(item, ToolResult) else item.content
            counts["도구 결과"] += estimate({"type": "function_call_output", "call_id": item.call_id,
                                          "output": output})
    return counts
