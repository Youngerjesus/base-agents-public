"""모델의 입력 예산과 실측된 과소 추정분을 제공자별로 분리한다."""

from dataclasses import dataclass, field
import re

from .context_breakdown import ContextLimits

DENSE = re.compile(r"[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u3400-\u9fff\uac00-\ud7a3\uf900-\ufaff]")


def rough(text: str, unit: int) -> int:
    if text.isascii():
        return (len(text) + unit - 1) // unit
    rest = DENSE.sub("", text)
    return len(text) - len(rest) + (len(rest.encode("utf-8", "replace")) + unit - 1) // unit


@dataclass
class ModelBudgets:
    default: ContextLimits
    profiles: dict[str, ContextLimits]
    margins: dict[str, int] = field(default_factory=dict)
    active: str = ""

    @classmethod
    def load(cls, default, data):
        from dataclasses import replace
        if not isinstance(data, dict):
            raise ValueError("context_models 설정은 표여야 합니다")
        return cls(default, {k: replace(default, **v) for k, v in data.items()})

    def select(self, provider, name):
        self.active = f"{provider}/{name}"
        return self.profiles.get(self.active, self.profiles.get(name, self.default))

    @property
    def margin(self):
        return self.margins.get(self.active, 0)

    def observe(self, estimate, measured):
        self.margins[self.active] = max(0, measured - estimate)
