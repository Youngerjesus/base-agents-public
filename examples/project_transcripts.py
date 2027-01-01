"""Run a fixed workflow offline and verify every role and rejected draft."""

import json

from youngerjesus_base_agents import AIAgent, Transcript


def main():
    session = Transcript.for_project("report-example")
    experts = [session.child(f"expert-{i}") for i in range(1, 7)]
    lead, judge, match = [session.child(role) for role in ("lead", "judge", "match")]

    def ask(log, question, answer):
        agent = AIAgent(lambda history: answer, 1, transcript=log, trace=lambda _: None)
        return agent.run_conversation(question)

    with session.run():
        notes = [ask(log, "Check your source", f"{log.role} checked") for log in experts]
        for candidate in ("417", "417 [card.txt]"):
            draft = ask(lead, "\n".join(notes), candidate)
            with judge.run():
                accepted = "[card.txt]" in draft
                judge.validation(draft, accepted=accepted, reason="source cited" if accepted else "missing source")
            if accepted:
                break
        ask(match, draft, "matched")

    def events(log):
        return [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]

    for log in [session, *experts, lead, judge, match]:
        assert events(log)[-1]["event"] == "Completed", log.role
    assert [r["data"]["accepted"] for r in events(judge) if r["event"] == "Validation"] == [False, True]
    print(session.path.parent)


if __name__ == "__main__":
    main()
