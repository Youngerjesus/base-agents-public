"""Ask independent questions through an application-owned, synchronous callback."""

from collections.abc import Callable
from copy import deepcopy
import json
import tomllib

from ..paths import DEFAULT_CONFIG
from .registry import InvalidToolArguments, ToolRegistry


def register_clarify(registry: ToolRegistry, callback: Callable[[list[dict]], dict], *,
                     settings: dict | None = None) -> None:
    """Bind callback(questions) -> {outcome, answers: {qid: value}, notice?}."""
    if not callable(callback):
        raise TypeError("clarify requires a callback")
    with DEFAULT_CONFIG.open("rb") as source:
        limits = tomllib.load(source)["clarify"]
    if settings is not None:
        if not isinstance(settings, dict) or settings.keys() - limits.keys():
            raise ValueError("Invalid clarify settings")
        limits.update(settings)
    if any(type(n) is not int or n < 1 for n in limits.values()):
        raise ValueError("Clarify limits must be positive integers")
    fields = {
        "question": {"type": "string"},
        "choices": {"type": ["array", "null"], "items": {"type": "string"},
                    "maxItems": limits["max_choices"]},
        "multi_select": {"type": "boolean"},
    }

    def clarify(questions):
        form = []
        for index, item in enumerate(questions):
            text = item["question"].strip()
            choices = [s.strip() for s in item["choices"] or []]
            if not text or any(not s for s in choices):
                raise InvalidToolArguments("Questions and choices cannot be blank")
            if item["multi_select"] and not choices:
                raise InvalidToolArguments("Multiple selection requires choices")
            form.append({"qid": f"q{index}", "question": text, "choices": choices or None,
                         "multi_select": item["multi_select"]})
        try:
            reply = callback(deepcopy(form))
        except Exception as error:
            raise RuntimeError("Clarify callback failed") from error
        return _result(form, reply)

    registry.register_builtin(
        "clarify",
        "Ask the user for missing decisions. Group independent questions in one call. "
        "Use null choices for free text, otherwise put your recommendation first. "
        "Set multi_select for multiple selections. Never request secrets or authorize actions. "
        "Skipped or unanswered questions do not imply consent.",
        {"questions": {"type": "array", "minItems": 1, "maxItems": limits["max_questions"],
                       "items": {"type": "object", "properties": fields, "required": list(fields),
                                 "additionalProperties": False}}}, clarify)


def _result(form, reply):
    if not isinstance(reply, dict) or reply.get("outcome") not in (
            "submitted", "cancelled", "timed_out", "undelivered"):
        raise ValueError("Invalid clarify outcome")
    answers = reply.get("answers", {})
    if not isinstance(answers, dict) or answers.keys() - {q["qid"] for q in form}:
        raise ValueError("Invalid clarify answers")
    responses = []
    for item in form:
        key = item["qid"]
        answer = answers.get(key)
        if item["multi_select"] and answer is not None:
            values = [answer] if isinstance(answer, str) else answer
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ValueError("Invalid multiple selection")
            answer = [v.strip() for v in values if v.strip()]
        elif answer is not None:
            if not isinstance(answer, str):
                raise ValueError("Invalid single answer")
            answer = answer.strip()
        status = "answered" if answer else "skipped" if key in answers else "unanswered"
        responses.append({"question": item["question"], "choices_offered": item["choices"],
                          "status": status, "user_response": answer or None})
    result = {"responses": responses, "outcome": reply["outcome"]}
    if reply.get("notice"):
        result["notice"] = str(reply["notice"])
    return json.dumps(result, ensure_ascii=False)
