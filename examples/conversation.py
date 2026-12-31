"""Carry one user's completed turn into another without calling an external service."""

from youngerjesus_base_agents import AIAgent, Question


def previous_question(history):
    questions = [message.text for message in history if isinstance(message, Question)]
    if len(questions) == 1:
        return "I'll keep this question in the current conversation."
    return f"Your previous question was '{questions[-2]}'"


def main():
    agent = AIAgent(previous_question, max_model_calls=1)
    history = ()
    for question in ["When does the store open?", "What did I ask you first?"]:
        turn = []
        answer = agent.run_conversation(question, conversation_history=history, record=turn.append)
        history += tuple(turn)
        print(answer)


if __name__ == "__main__":
    main()
