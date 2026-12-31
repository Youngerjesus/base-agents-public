from youngerjesus_base_agents import AIAgent, FileResult, Question, ReadFile
from youngerjesus_base_agents.agent.messages import Answer
from youngerjesus_base_agents.providers.demo import direct, repeat


def test_previous_turn_and_current_tool_round_are_ordered(tmp_path):
    path = tmp_path / "note"
    read = ReadFile("read-1", path)
    previous = (Question("첫 질문"), Answer("첫 답"))
    saved = []

    def model(history):
        assert history == previous + tuple(saved)
        return read if isinstance(history[-1], Question) else "둘째 답"

    def save(message):
        if message == read:
            # 요청이 기록된 뒤에야 파일을 열 수 있다.
            path.write_text("요청 기록 완료")
        saved.append(message)

    assert AIAgent(model, 2).run_conversation(
        "둘째 질문", conversation_history=previous, record=save,
    ) == "둘째 답"
    assert saved == [Question("둘째 질문"), read, FileResult("read-1", "요청 기록 완료"), Answer("둘째 답")]


def test_demo_starts_call_numbering_again_for_current_question(tmp_path):
    previous = (Question("첫 질문"), ReadFile("read-1", tmp_path / "note"),
                FileResult("read-1", "내용"), Answer("첫 답"))
    history = previous + (Question("둘째 질문"),)
    assert direct(history) == "질문을 받았습니다. 둘째 질문"
    assert repeat(history).call_id == "read-1"
