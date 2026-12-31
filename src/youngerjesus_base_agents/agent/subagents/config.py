"""도구 인자로 변경할 수 없는 위임 설정."""

from dataclasses import dataclass, field
from math import isfinite

from ...tools.toolsets import BUNDLES, TOOLSETS


@dataclass(frozen=True)
class DelegationSettings:
    max_concurrent_children: int
    max_iterations: int
    toolsets: list[str]
    compression_threshold_tokens: int
    keep_recent_pairs: int
    max_summary_chars: int
    summary_headroom_fraction: float
    output_retries: int = 1
    max_spawn_depth: int = 1
    auto_resume_attempts: int = 1
    auto_resume_delay: float = 1
    allowed_models: list[str] = field(default_factory=list)
    profiles: dict = field(default_factory=dict)

    def __post_init__(self):
        from ..iteration_budget import iteration_limit
        object.__setattr__(self, "max_iterations", iteration_limit(self.max_iterations, "delegation.max_iterations"))
        if (type(self.auto_resume_delay) not in (float, int) or not isfinite(self.auto_resume_delay)
                or self.auto_resume_delay < 0):
            raise ValueError("자동 재개 대기는 0 이상의 초 단위입니다")
        for key, minimum in (("auto_resume_attempts", 0), ("max_concurrent_children", 1), ("max_iterations", 1), ("keep_recent_pairs", 1),
                             ("max_spawn_depth", 1), ("output_retries", 0), ("compression_threshold_tokens", 0), ("max_summary_chars", 0)):
            value = getattr(self, key)
            if type(value) is not int or value < minimum:
                raise ValueError(f"delegation.{key}는 {minimum} 이상의 정수여야 합니다")
        from .routes import EFFORTS
        if (not isinstance(self.allowed_models, list) or not isinstance(self.profiles, dict)
                or any(not isinstance(m, str) or not m.strip() for m in self.allowed_models)):
            raise ValueError("delegation 자식 모델과 프로필 설정을 확인하세요")
        for name, options in self.profiles.items():
            if (not name or not isinstance(options, dict) or set(options) - {"model", "reasoning_effort", "toolsets"}
                    or "model" in options and options["model"] not in self.allowed_models
                    or "reasoning_effort" in options and options["reasoning_effort"] not in EFFORTS
                    or not isinstance(options.get("toolsets", []), list)
                    or any(not isinstance(t, str) or t not in TOOLSETS and t not in BUNDLES
                           for t in options.get("toolsets", []))):
                raise ValueError("delegation.profiles의 모델, 추론 수준, 도구 묶음을 확인하세요")
        fraction = self.summary_headroom_fraction
        if type(fraction) not in (float, int) or not 0 < fraction <= 1:
            raise ValueError("delegation.summary_headroom_fraction은 0 초과 1 이하입니다")
        if not isinstance(self.toolsets, list) or any(
            not isinstance(t, str) or t not in TOOLSETS and t not in BUNDLES for t in self.toolsets
        ):
            raise ValueError("delegation.toolsets에 등록된 도구 묶음 이름을 지정하세요")
