import json

import pytest

from youngerjesus_base_agents import AIAgent, ToolCall, ToolRegistry, ToolResult, register_clarify
from youngerjesus_base_agents.hermes_cli.clarify_transport import ask
from youngerjesus_base_agents.tools.registry import InvalidToolArguments


def test_clarify_round_trip():
    registry = ToolRegistry()
    prompts = []
    entries = iter(["5", "2", "2,1", "=3", "Paris", "", "/cancel"])

    def read(prompt):
        prompts.append(prompt)
        return next(entries)

    register_clarify(registry, lambda form: ask(form, read), settings={"max_questions": 7})
    choice = {"question": "Color?", "choices": ["red", "blue"]}
    free = {"question": "City?"}

    def model(history):
        if not isinstance(history[-1], ToolResult):
            return ToolCall("form", "clarify", {"questions": [
                choice, choice | {"multi_select": True}, choice, free, free, free, free]})
        assert history[-1].call_id == "form"
        result = json.loads(history[-1].output)
        assert result["outcome"] == "cancelled"
        rows = result["responses"]
        assert rows[0]["choices_offered"] == ["red", "blue"]
        assert [r["user_response"] for r in rows] == ["blue", ["blue", "red"], "3", "Paris", None, None, None]
        assert [r["status"] for r in rows] == ["answered"] * 4 + ["skipped", "unanswered", "unanswered"]
        return "done"

    assert AIAgent(model, 2, registry=registry).run_conversation("decide") == "done"
    assert "red (추천)" in prompts[0]
    assert len(prompts) == 7


@pytest.mark.parametrize("questions", [
    [], [{"question": " "}], [{"question": "A"}, {"question": "B", "choices": [" "]}],
    [{"question": "A", "choices": ["1", "2", "3"]}], [{"question": "A"}] * 3,
    [{"question": "A", "multi_select": True}], [{"question": "A", "multi_select": "yes"}],
])
def test_invalid_form_never_prompts(questions):
    registry = ToolRegistry()
    register_clarify(registry, lambda form: pytest.fail("prompted"), settings={"max_questions": 2, "max_choices": 2})
    with pytest.raises(InvalidToolArguments):
        registry.execute("clarify", {"questions": questions})


def test_callback_ids_and_statuses():
    registry = ToolRegistry()

    def answer(form):
        assert [q["qid"] for q in form] == ["q0", "q1"]
        form[0]["question"] = "changed"
        return {"outcome": "timed_out", "answers": {"q1": "Yes"}, "notice": "Expired"}

    register_clarify(registry, answer)
    result = json.loads(registry.execute("clarify", {"questions": [{"question": "A"}, {"question": "B"}]}))
    assert result["notice"] == "Expired"
    assert result["responses"][0] == dict(question="A", choices_offered=None, status="unanswered", user_response=None)
    assert result["responses"][1]["user_response"] == "Yes"


def test_closed_input_is_not_consent():
    def closed(prompt):
        raise EOFError

    registry = ToolRegistry()
    register_clarify(registry, lambda form: ask(form, closed))
    result = json.loads(registry.execute("clarify", {"questions": [{"question": "A", "choices": ["yes", "no"]}]}))
    assert result["outcome"] == "undelivered"
    assert result["responses"][0]["status"] == "unanswered"
    assert result["responses"][0]["user_response"] is None


def test_app_owned_clarify_keeps_its_own_schema():
    tools = ToolRegistry()
    tools.register("clarify", "Custom form", {"questions": {"type": "array", "items": {"type": "object"}}},
                   lambda questions: json.dumps(questions))
    assert json.loads(tools.execute("clarify", {"questions": [{"topic": "x"}]})) == [{"topic": "x"}]


def test_submitted_answer_is_not_decorated():
    tools = ToolRegistry()
    register_clarify(tools, lambda form: ask(form, lambda prompt: "1"))
    result = json.loads(tools.execute("clarify", {"questions": [{"question": "Color?", "choices": ["red", "blue"]}]}))
    assert result["outcome"] == "submitted"
    assert result["responses"][0]["user_response"] == "red"
