"""승인 UI는 요청만 표시하며 모델 메시지나 권한 설정을 변경하지 않는다."""

from dataclasses import dataclass
from enum import StrEnum
import json
from pathlib import Path
import unicodedata

from ..tools.builtin.files.guards import preview


class Answer(StrEnum):
    ONCE = "once"
    SESSION = "session"
    DENY = "deny"
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class Request:
    tool: str
    reason: str
    detail: str
    session_allowed: bool
    timeout: int

    def render(self) -> str:
        choices = "1 한 번 허용" + (" · 2 세션 허용" if self.session_allowed else "") + " · 3 거부"
        text = (f"승인 요청 · {self.tool} · {REASONS[self.reason]}\n{self.detail}\n"
                f"{choices}  ({self.timeout}초 이내 숫자 + Enter)")
        return "".join(c if c == "\n" or unicodedata.category(c) not in ("Cc", "Cf")
                       else ascii(c)[1:-1] for c in text)


REASONS = {
    "memory": "프로필 기억 변경",
    "skills": "프로젝트 스킬 변경",
    "deletion": "파일 삭제", "permissions": "권한 변경", "git": "Git 변경 손실 가능",
    "inline": "인라인 코드 실행", "tool_rule": "도구별 직접 승인", "protected": "지침 파일 변경",
}


def describe(root: Path, name: str, args: dict) -> str:
    if name in ("write_file", "patch"):
        detail = preview(root, name, args)
    else:
        detail = json.dumps(args, ensure_ascii=False, indent=2)
    return f"작업 폴더  {json.dumps(str(root), ensure_ascii=False)}\n{detail}"
