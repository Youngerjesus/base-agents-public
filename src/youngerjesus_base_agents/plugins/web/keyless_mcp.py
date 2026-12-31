"""승인된 두 공개 MCP 서버의 단발 JSON-RPC 검색·추출 응답을 읽는다."""

import json
from uuid import uuid4

from ...agent.web_search_provider import WebError

SESSION = uuid4().hex
ENDPOINTS = {"exa": "https://mcp.exa.ai/mcp", "parallel": "https://search.parallel.ai/mcp"}


def mcp_call(provider, tool, args):
    data = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}}
    response = provider.request(ENDPOINTS[provider.name], data=data,
                                headers={"Accept": "application/json, text/event-stream"})
    body = response.text.strip()
    for raw in ([body] if body.startswith("{") else
                [line[5:].strip() for line in body.splitlines() if line.startswith("data:")]):
        if not raw.startswith("{"):
            continue
        value = json.loads(raw)
        result = value.get("result", {})
        if value.get("error") or result.get("isError"):
            throttle = any(term in raw.lower() for term in ("rate limit", "rate_limit", "quota", "throttl", "429"))
            raise WebError("할당량 초과" if throttle else "서비스 응답 오류", throttle)
        text = "\n".join(part["text"] for part in result.get("content", []) if part.get("text"))
        if text:
            return text
    raise WebError("응답 본문 없음")
