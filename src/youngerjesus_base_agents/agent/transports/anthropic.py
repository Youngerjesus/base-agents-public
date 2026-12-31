"""Claude Messages의 블록과 완료 사건을 검증한 뒤에만 도구를 넘긴다."""

import json
import os
import httpx

from . import native
from ..messages import TurnError
from ..stream_delivery import IncompleteStream
from ..turn_observer_lifecycle import current_turn


def connect(secrets, options):
    key = (secrets.get("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or "").strip()
    if not key:
        raise TurnError("ANTHROPIC_API_KEY가 필요합니다")
    limit = options.get("max_tokens", 8192)
    if type(limit) is not int or limit <= 0:
        raise ValueError("providers.anthropic.max_tokens는 양의 정수입니다")
    client = httpx.Client(base_url="https://api.anthropic.com/v1/", follow_redirects=False,
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
    client.max_output = limit
    return client


def result(item, original):
    return {"type": "tool_result", "tool_use_id": original["id"], "content": item["output"],
            "is_error": item["is_error"]}


def convert(block):
    if block["type"] == "tool_use":
        return block["id"], block["name"], block["input"]


def streamed(chunks, show):
    started = stopped = False
    blocks, active, stats = {}, {}, {}
    reason = None
    for event in chunks:
        t = event["type"]
        if t == "ping":
            continue
        if t == "error":
            if event["error"]["type"] in {"overloaded_error", "api_error", "rate_limit_error"}:
                raise IncompleteStream("Claude 일시적 스트림 오류")
            raise TurnError("Claude 스트림 오류")
        if stopped or (not started and t != "message_start"):
            raise TurnError("Claude 스트림 순서 오류")
        if t == "message_start":
            if started:
                raise TurnError("중복된 Claude 응답")
            started = True
            stats.update(event["message"].get("usage", {}))
        elif t == "content_block_start":
            index = event["index"]
            if index in blocks or reason:
                raise TurnError("Claude 블록 순서 오류")
            blocks[index] = event["content_block"].copy()
            active[index] = []
        elif t == "content_block_delta":
            i, delta = event["index"], event["delta"]
            if i not in active:
                raise TurnError("열리지 않은 Claude 블록입니다")
            if delta["type"] == "input_json_delta":
                active[i].append(delta["partial_json"])
            else:
                for key in ("text", "thinking", "signature"):
                    if key in delta:
                        blocks[i][key] = blocks[i].get(key, "") + delta[key]
                        if key == "text" and blocks[i]["type"] == "text":
                            show(delta[key])
        elif t == "content_block_stop":
            i = event["index"]
            fragments = active.pop(i)
            if fragments:
                try:
                    blocks[i]["input"] = json.loads("".join(fragments))
                except json.JSONDecodeError:
                    # 거절·중단 여부를 먼저 판정하고 미완성 인자는 실행 전에 거부한다.
                    blocks[i]["input"] = None
        elif t == "message_delta":
            stats.update(event.get("usage", {}))
            reason = event["delta"].get("stop_reason") or reason
        elif t == "message_stop":
            stopped = True
    # max_tokens에서는 tool_use 블록을 닫지 않고 message_stop이 올 수 있다.
    # 이 상태는 parse에서 반드시 폐기한다. 정상 완료와 실제 단절에는 적용하지 않는다.
    if (active and reason != "max_tokens") or not stopped or not reason or set(blocks) != set(range(len(blocks))):
        raise IncompleteStream("Claude 응답이 완료되기 전에 중단되었습니다")
    return {"content": [blocks[i] for i in range(len(blocks))], "usage": stats, "stop_reason": reason}


def parse(data, trace):
    reason = data.get("stop_reason")
    stats = data.get("usage", {})
    read, write = stats.get("cache_read_input_tokens"), stats.get("cache_creation_input_tokens")
    inputs = stats.get("input_tokens")
    if inputs is not None:
        inputs += (read or 0) + (write or 0)
    native.usage(inputs, stats.get("output_tokens"), read, trace)
    if write is not None and (observer := current_turn.get()):
        observer.cache_writes = write
        observer.emit("CacheCreation", tokens=write)
    if reason == "max_tokens":
        from ..turn_truncation import OutputLimit
        blocks = data.get("content", [])
        raise OutputLimit("".join(b["text"] for b in blocks if b["type"] == "text"),
                          tools=any(b["type"] == "tool_use" for b in blocks))
    if reason not in {"end_turn", "tool_use", "stop_sequence"}:
        raise TurnError({"refusal": "Claude 응답 거절"}.get(
            reason, "Claude 응답 미완료"))
    blocks = data["content"]
    if any(b["type"] == "tool_use" for b in blocks) != (reason == "tool_use"):
        raise TurnError("Claude 도구 호출과 완료 사유가 일치하지 않습니다")
    text = "".join(b["text"] for b in blocks if b["type"] == "text")
    return native.complete(blocks, convert, text)


def send(client, request, preview, trace):
    if isinstance(request["input"], str):
        preview = None
    messages = native.messages(request, "content", "assistant",
                               lambda t: {"type": "text", "text": t}, result)
    body = {"system": request["instructions"], "messages": messages, "model": request["model"],
            "max_tokens": min(client.max_output, request.get("max_output_tokens", client.max_output)),
            "stream": bool(preview)}
    if "reasoning" in request:
        body.update(thinking={"type": "adaptive"}, output_config=request["reasoning"])
    if request.get("tools"):
        body["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": native.parameters(t)}
                         for t in request["tools"]]
    return native.exchange(client, "messages", body, request.get("timeout"), preview,
                           lambda chunks, show: parse(streamed(chunks, show) if preview else chunks[0], trace))
