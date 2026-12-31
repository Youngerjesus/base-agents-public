from unittest.mock import Mock

import pytest

from youngerjesus_base_agents import FileResult, Question, ReadFile, TurnError, run_turn


def test_text_ends_turn_without_reading(monkeypatch, tmp_path):
    read = Mock(side_effect=AssertionError("예상하지 않은 파일 읽기"))
    monkeypatch.setattr(type(tmp_path), "read_text", read)
    model = Mock(return_value="바로 답합니다")
    assert run_turn("질문", model, max_model_calls=1) == "바로 답합니다"
    model.assert_called_once_with((Question("질문"),))
    read.assert_not_called()


def test_two_reads_preserve_each_input_and_id(tmp_path):
    first = ReadFile("alpha", tmp_path / "first.txt")
    second = ReadFile("beta", tmp_path / "second.txt")
    first.path.write_text("첫 결과", encoding="utf-8")
    second.path.write_text("둘째 결과", encoding="utf-8")
    model = Mock(side_effect=[first, second, "완료"])
    assert run_turn("둘 다 읽어줘", model, max_model_calls=3) == "완료"
    start = (Question("둘 다 읽어줘"),)
    middle = start + (first, FileResult("alpha", "첫 결과"))
    end = middle + (second, FileResult("beta", "둘째 결과"))
    assert [call.args[0] for call in model.call_args_list] == [start, middle, end]


def test_read_error_stops_before_another_model_call(tmp_path):
    model = Mock(return_value=ReadFile("missing-id", tmp_path / "absent"))
    with pytest.raises(TurnError, match="파일 읽기 실패.*missing-id.*absent"):
        run_turn("읽어줘", model, max_model_calls=2)
    assert model.call_count == 1


def test_repeated_requests_cannot_call_model_past_limit(tmp_path):
    path = tmp_path / "file"
    path.touch()
    model = Mock(side_effect=[ReadFile("a", path), ReadFile("b", path), "늦은 답"])
    with pytest.raises(TurnError, match="모델 호출 한도"):
        run_turn("계속", model, max_model_calls=2)
    assert model.call_count == 2


def test_agent_reuses_settings_but_starts_each_turn_with_its_own_question(tmp_path):
    from youngerjesus_base_agents.run_agent import AIAgent

    path = tmp_path / "note.txt"
    path.write_text("첫 자료", encoding="utf-8")
    request = ReadFile("first", path)
    model = Mock(side_effect=[request, "첫 답", "둘째 답"])
    trace = []
    agent = AIAgent(model=model, max_model_calls=2, trace=trace.append)

    assert agent.run_conversation("첫 질문") == "첫 답"
    assert agent.run_conversation("둘째 질문") == "둘째 답"
    model.assert_called_with((Question("둘째 질문"),))
    assert trace[-1] == "모델 호출 1"
