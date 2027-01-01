"""키와 응답 원문을 진단에 남기지 않는 네이티브 HTTP와 스트림 처리."""

from dataclasses import replace
import json
import httpx

from .. import transcript
from ..interrupt_control import poll_stop
from ..messages import ToolCall, TurnError
from ..retry_utils import RateLimited, TransientError, retry_seconds
from ..stream_delivery import IncompleteStream
from ..turn_observer_lifecycle import current_turn
from ..turn_overflow import ProviderOverflow


def complete(blocks, convert, public):
    items, calls, ids, signatures = [], [], set(), set()
    for block in blocks:
        from ..turn_tool_validation import BrokenCall
        try:
            converted = convert(block)
        except (KeyError, TypeError, AttributeError) as error:
            raise BrokenCall("도구 호출 정보가 불완전합니다") from error
        if not converted:
            items.append({"type": "part", "native": block})
            continue
        key, name, args = converted
        if isinstance(key, str) and key in ids:
            raise TurnError("중복 도구 호출 ID")
        if (not isinstance(key, str) or not key.strip()
                or not isinstance(name, str) or not name.strip() or not isinstance(args, dict)):
            raise BrokenCall("도구 호출 ID·이름·인자가 누락되었습니다")
        ids.add(key)
        signature = name, json.dumps(args, sort_keys=True, allow_nan=False)
        if signature in signatures:
            continue
        signatures.add(signature)
        items.append({"type": "function_call", "native": block, "call_id": key})
        calls.append(ToolCall(key, name, args, batch_index=len(calls)))
    if not calls:
        if not public.strip():
            from ..turn_empty_response import EmptyResponse
            raise EmptyResponse("모델이 답변 없이 종료했습니다")
        return public
    calls[0] = replace(calls[0], output_items=tuple(items))
    return calls[0] if len(calls) == 1 else tuple(calls)


def messages(request, key, assistant, text, result):
    rows, calls = [], {}
    inputs = request["input"]
    if isinstance(inputs, str):
        inputs = [{"role": "user", "content": inputs}]
    for item in inputs:
        if "role" in item:
            role = assistant if item["role"] == "assistant" else "user"
            block = text(item["content"])
        elif item.get("type") == "function_call_output":
            role = "user"
            block = result(item, calls.pop(item["call_id"]))
        elif "native" in item:
            role, block = assistant, item["native"]
            if item.get("type") == "function_call":
                calls[item["call_id"]] = block
        else:
            raise TurnError("다른 제공자의 호출 이력을 재전송할 수 없습니다")
        if not rows or rows[-1]["role"] != role:
            rows.append({"role": role, key: []})
        rows[-1][key].append(block)
    if calls:
        raise TurnError("도구 결과가 누락되어 재전송할 수 없습니다")
    return rows


def usage(inputs, outputs, cached, trace):
    if type(inputs) is int and type(outputs) is int:
        if observer := current_turn.get():
            observer.record_usage(inputs, outputs, cached)
        trace(f"토큰 입력 {inputs} · 출력 {outputs}")


def status(response):
    code = response.status_code
    if code == 200:
        return
    raw = response.read()
    try:
        detail = json.loads(raw)
    except (ValueError, UnicodeError):
        detail = raw.decode(errors="replace")
    transcript.record("ModelResponse", status=code, body=detail)
    body = raw.lower()
    if code == 401:
        from ..credential_auth_recovery import AuthenticationFailed
        raise AuthenticationFailed("모델 API 인증 실패 (HTTP 401)")
    if code == 400 and b"credit balance" in body:
        raise TurnError("모델 API 크레딧 잔액 부족 (HTTP 400)")
    if code == 413 or code == 400 and any(t in body for t in (
        b"input token count", b"prompt is too long", b"context window", b"too many tokens"
    )):
        raise ProviderOverflow("제공자 문맥 한도 초과")
    if code in (408, 429, 500, 502, 503, 504, 529) and not any(
        t in body for t in (b"limit: 0", b"insufficient_quota", b"billing")
    ):
        failure = RateLimited if code == 429 else TransientError
        raise failure(f"일시적 API 오류 (HTTP {code})",
                             retry_after=retry_seconds(response.headers.get("retry-after")))
    label = {401: "인증 실패", 403: "권한 거부", 429: "할당량 초과", 404: "모델 이름 확인"}.get(code, "요청 실패")
    raise TurnError(f"모델 API {label} (HTTP {code})")


def events(response):
    data = []
    for line in response.iter_lines():
        poll_stop()
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            yield json.loads("\n".join(data))
            data.clear()
    if data:
        raise IncompleteStream("이벤트가 끝나기 전에 스트림이 끊겼습니다")


def exchange(client, url, body, timeout, preview, parse):
    observer = current_turn.get()
    count = size = 0
    done = False

    def show(delta):
        nonlocal count, size
        if preview and delta:
            count += 1
            size += len(delta)
            preview(delta)
            if count == 1 and observer:
                observer.emit("StreamFirstText", chars=size)

    if preview and observer:
        observer.emit("StreamStarted")
    try:
        provider = "anthropic" if url == "messages" else "gemini"
        with (transcript.exchange(provider, body, endpoint=url),
              client.stream("POST", url, json=body, timeout=timeout) as response):
            status(response)
            if preview:
                with transcript.streamed(events(response)) as chunks:
                    answer = parse(chunks, show)
            else:
                response.read()
                try:
                    data = response.json()
                except ValueError:
                    transcript.record("ModelResponse", body=response.text, malformed=True)
                    raise
                transcript.record("ModelResponse", body=data)
                answer = parse([data], show)
            done = True
            return answer
    except httpx.TransportError as error:
        raise TransientError(f"모델 전송 오류 ({type(error).__name__})") from error
    except (KeyError, IndexError, AttributeError, ValueError, TypeError) as error:
        raise TurnError("모델 응답 구조 또는 도구 인자가 올바르지 않습니다") from error
    finally:
        if preview:
            preview("")
            if observer:
                observer.emit("StreamCompleted" if done else "StreamFailed", parts=count, chars=size)


def parameters(tool):
    """Responses strict에서 null을 채우던 선택 인자를 네이티브 API에선 생략할 수 있다."""
    from copy import deepcopy
    schema = deepcopy(tool["parameters"])
    if tool["name"] == "delegate_task":
        schema["required"] = ["action"]
        props = schema["properties"]
        props["tasks"]["items"]["required"] = ["goal"]
        props["message"]["description"] = "continue와 steer 전용. spawn이면 생략한다."
        props["subagent_id"]["description"] = "기존 자식 제어 전용. spawn이면 생략한다."
    return schema
