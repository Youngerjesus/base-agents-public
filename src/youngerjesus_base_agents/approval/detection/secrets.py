"""경험과 기억에 비밀을 남기지 않기 위한 공통 검사."""

import re

_SECRET = re.compile(
    r"-----BEGIN [\w ]*PRIVATE KEY|\b(?:sk-[\w-]{12,}|gh[pousr]_[\w]+|AKIA[A-Z0-9]{16})|"
    r"\b(?:[\w-]*(?:api[_-]?key|secret|password|passwd|token)|authorization)\s*['\"]?\s*[:=]|"
    r"\bbearer\s+\S+|://[^/\s:]+:[^/\s@]+@",
    re.I,
)


def safe_text(text):
    return "\0" not in text and not _SECRET.search(text)
