"""Google AI Studio의 GenerateContent. 서명은 받은 조각에 그대로 둔다."""

import os
from uuid import uuid4

import httpx

from . import native
from ..messages import TurnError
from ..stream_delivery import IncompleteStream


def connect(secrets, config):
    names = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    selected = config.get("api_key_env")
    keys = {k: (secrets.get(k) or os.getenv(k) or "").strip() for k in names}
    if selected is None and len(set(keys.values()) - {""}) > 1:
        raise ValueError("두 Google 키가 다릅니다. providers.gemini.api_key_env를 지정하세요")
    if selected is not None and selected not in names:
        raise ValueError("Google 전용 키 이름을 지정하세요")
    key = keys[selected] if selected else next((v for v in keys.values() if v), None)
    if not key:
        raise TurnError("GEMINI_API_KEY 또는 GOOGLE_API_KEY가 필요합니다")
    client = httpx.Client(base_url="https://generativelanguage.googleapis.com/v1beta/",
                          headers={"x-goog-api-key": key}, follow_redirects=False)
    client.hermes_key_name = selected or next(k for k in names if keys[k])
    return client


def result(item, original):
    call = original["functionCall"]
    data = {"error" if item["is_error"] else "output": item["output"]}
    return {"functionResponse": {"name": call["name"], "response": data,
                                  **({"id": call["id"]} if "id" in call else {})}}


def convert(part):
    if "functionCall" in part:
        call = part["functionCall"]
        return call.get("id", uuid4().hex), call["name"], call["args"]


def parse(chunks, show, trace):
    parts, output, stats = [], [], {}
    finish = None
    for chunk in chunks:
        if chunk.get("promptFeedback", {}).get("blockReason"):
            raise TurnError("Google이 안전 사유로 입력을 차단했습니다")
        stats.update(chunk.get("usageMetadata", {}))
        for candidate in chunk.get("candidates", []):
            if finish or candidate.get("index", 0) != 0:
                raise TurnError("Gemini 응답 순서 오류")
            for part in candidate.get("content", {}).get("parts", []):
                parts.append(part)
                if "text" in part and not part.get("thought"):
                    output.append(part["text"])
                    show(part["text"])
            finish = candidate.get("finishReason")
    if not finish:
        raise IncompleteStream("Gemini 응답 완료 신호가 없습니다")
    outputs = stats.get("candidatesTokenCount")
    if outputs is not None:
        outputs += stats.get("thoughtsTokenCount", 0)
    native.usage(stats.get("promptTokenCount"), outputs, stats.get("cachedContentTokenCount"), trace)
    if finish == "MALFORMED_FUNCTION_CALL":
        from ..turn_tool_validation import BrokenCall
        raise BrokenCall("Gemini 도구 호출 형식 오류")
    if finish == "MAX_TOKENS":
        from ..turn_truncation import OutputLimit
        raise OutputLimit("".join(output), tools=any("functionCall" in part for part in parts))
    if finish != "STOP":
        raise TurnError("Gemini 안전 차단 또는 함수 호출 오류")
    return native.complete(parts, convert, "".join(output))


def send(client, request, preview, trace):
    if isinstance(request["input"], str):
        preview = None
    body = {"contents": native.messages(request, "parts", "model", lambda t: {"text": t}, result),
            "systemInstruction": {"parts": [{"text": request["instructions"]}]}}
    if request.get("tools"):
        body["tools"] = [{"functionDeclarations": [
            {"name": t["name"], "description": t["description"], "parametersJsonSchema": native.parameters(t)}
            for t in request["tools"]]}]
    options = {}
    if "max_output_tokens" in request:
        options["maxOutputTokens"] = request["max_output_tokens"]
    if "reasoning" in request:
        options["thinkingConfig"] = {"thinkingLevel": request["reasoning"]["effort"].upper()}
    if options:
        body["generationConfig"] = options
    action = "streamGenerateContent?alt=sse" if preview else "generateContent"
    return native.exchange(client, f"models/{request['model']}:{action}", body, request.get("timeout"),
                           preview, lambda chunks, show: parse(chunks, show, trace))
