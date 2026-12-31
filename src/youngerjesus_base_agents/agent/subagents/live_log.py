"""원문과 모델 인자는 제외하고 실행 중에도 읽을 수 있는 사건 목록을 제공한다."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS subagent_progress (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES subagent_runs(run_id),
    at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f','now')),
    event TEXT NOT NULL, detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS progress_by_run ON subagent_progress(run_id, id);
"""


def describe(row):
    event = row["event"]
    if event == "ModelCallStarted":
        return f'모델 요청 {row["model_id"]}회차'
    if event == "ModelCallCompleted":
        return "모델 응답 · " + ("답변" if row["decision"] == "answer" else "도구 선택")
    if event == "ToolSegment" and row["mode"] == "parallel":
        return f'병렬 도구 {row["count"]}건 시작'
    if event == "ToolCallRequested":
        return f'도구 #{row["tool_id"]} · {row["tool"]} 시작'
    if event in {"ToolCallCompleted", "ToolCallSkipped", "ToolCallFailed"}:
        return f'도구 #{row["tool_id"]} · {row.get("error_type") or "완료"}'
    return {
        "ModelCallFailed": "모델 요청 실패", "ApiRetry": "모델 재시도",
        "ProviderSwitched": "모델 장애 전환", "SubagentResumeScheduled": "자동 재개 대기",
        "SubagentSchemaChecked": "결과 형식 검사", "ContextCompressed": "문맥 압축",
        "SubagentSteerDelivered": "추가 지시 전달", "SubagentSteerMissed": "미전달 지시 있음",
        "SubagentStarted": "실행 시작", "SubagentFinished": "실행 종료",
    }.get(event)


def append(db, run_id, event, detail):
    db.execute("INSERT INTO subagent_progress(run_id,event,detail) VALUES(?,?,?)", (run_id, event, detail))


def record(session, row):
    detail = describe(row)
    if detail and session.db is not None:
        with session.db:
            append(session.db, session.run_id, row["event"], detail)


def read(chat, identifier=None):
    return chat.store.db.execute("""
        SELECT s.subagent_id, r.run_id, p.at, p.detail
        FROM resumable_subagents s JOIN subagent_runs r USING(session_id)
        JOIN subagent_progress p ON p.run_id = r.run_id
        WHERE s.parent_id=? AND (? IS NULL OR s.subagent_id=?)
        ORDER BY p.id""", (chat.session_id, identifier, identifier))
