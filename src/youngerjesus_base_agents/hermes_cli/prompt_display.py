"""이번 세션에서 다음 요청에 적용할 지침을 로컬로 표시한다."""

import re

from ..agent.context_breakdown import estimate
from ..agent.messages import History
from ..agent.system_prompt import instructions, parts
from ..tools.registry import ToolRegistry


def report(registry: ToolRegistry, history: History, state: str) -> str:
    base = registry.prompt
    assert base
    lines = [f"시스템 지침 · {state} · 추정 {estimate(instructions(registry, history)):,} 토큰"]
    if registry.workspace_fd is not None and not registry.prompt_builder:
        lines.append("읽기 정책에 따라 지침 파일 자동 로딩 안 함")
    if not base.sources:
        lines.append("기본 역할 · 파일 지침 없음")
    for source in base.sources:
        lines.append(f"{source.path} · {source.status}")
    if base.truncated:
        lines.append("프로젝트 지침 병합 후 중간 생략 · 아래는 실제 적용 부분")
    for label, body in zip(("기본 지침", "프로젝트", "이번 요청"), parts(registry, history)):
        lines.extend([f"\n[{label}] 추정 {estimate(body):,} 토큰", body or "없음"])
    for hint in base.hints(history):
        lines.append(f"\n[도구 결과에 포함] {hint.path} · {hint.status}\n{hint.text}")
    lines.append("\n/prompt refresh로 파일을 다시 읽을 수 있습니다.")
    return re.sub(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]", "�", "\n".join(lines))
