"""완료한 턴의 공개 본문만 두 FTS5 색인에 연결한다. 원문은 messages 한 곳에 둔다."""

import sqlite3

# 결과에서 직전 호출의 이름과 파일 경로만 읽는다. 제공자 항목과 전체 호출 인자는 투영하지 않는다.
_SOURCE = """
CREATE VIEW messages_fts_src AS
SELECT m.id, m.session_id, m.turn_id,
       CASE m.kind WHEN 'Question' THEN 'user' WHEN 'Answer' THEN 'assistant' ELSE 'tool' END AS role,
       CASE WHEN c.kind='ReadFile' THEN 'read_file' ELSE json_extract(c.payload,'$.name') END AS tool,
       CASE WHEN c.kind='ReadFile' THEN json_extract(c.payload,'$.path')
            ELSE json_extract(c.payload,'$.arguments.path') END AS path,
       json_extract(m.payload,'$.call_id') AS call_id,
       CASE WHEN m.kind IN ('Question','Answer') THEN json_extract(m.payload,'$.text')
            ELSE json_extract(m.payload,'$.content') END AS body
FROM messages m
LEFT JOIN messages c ON c.id = CASE WHEN m.kind IN ('ToolResult','FileResult') THEN
    (SELECT max(p.id) FROM messages p
     WHERE p.session_id=m.session_id AND p.turn_id=m.turn_id AND p.id<m.id) END
WHERE m.kind IN ('Question','Answer','ToolResult','FileResult')
  AND (m.kind IN ('Question','Answer') OR
       (c.kind IN ('ReadFile','ToolCall') AND json_extract(c.payload,'$.call_id')=json_extract(m.payload,'$.call_id')
        AND coalesce(json_extract(c.payload,'$.name'),'') <> 'session_search'
        AND coalesce(json_extract(m.payload, '$.exclude_recall'), 0)=0))
  AND EXISTS (SELECT 1 FROM messages a WHERE a.session_id=m.session_id AND a.turn_id=m.turn_id AND a.kind='Answer');
"""
_INDEXES = ("messages_fts", "messages_fts_trigram")


def _sync(row: str, remove: bool) -> str:
    statements = []
    for table in _INDEXES:
        columns = "rowid,body,tool,path"
        values = "id,body,tool,path"
        if remove:
            columns = f"{table}," + columns
            values = "'delete'," + values
        statements.append(f"""INSERT INTO {table}({columns})
          SELECT {values} FROM messages_fts_src
          WHERE session_id={row}.session_id AND turn_id={row}.turn_id;""")
    return "\n".join(statements)


def _schema():
    # 순서대로 append하는 동안 Answer가 도착할 때 한 번 색인한다.
    # 수정·삭제 시 이웃 도구 호출과 완료 여부가 바뀔 수 있어 영향받은 턴을 다시 투영한다.
    yield "CREATE INDEX IF NOT EXISTS messages_by_turn ON messages(session_id, turn_id, id)"
    yield "CREATE INDEX IF NOT EXISTS completed_turns ON messages(session_id, turn_id) WHERE kind='Answer'"
    yield _SOURCE
    for table in _INDEXES:
        tokenizer = "trigram" if table.endswith("trigram") else "unicode61"
        yield f"""CREATE VIRTUAL TABLE {table} USING fts5(body,tool,path,content='messages_fts_src',
                                                        content_rowid='id',tokenize='{tokenizer}')"""
        yield f"INSERT INTO {table}({table}) VALUES('rebuild')"
    yield f"""CREATE TRIGGER recall_insert AFTER INSERT ON messages WHEN new.kind='Answer'
              BEGIN {_sync("new", False)} END"""
    for event in ("DELETE", "UPDATE"):
        yield f"""CREATE TRIGGER recall_before_{event} BEFORE {event} ON messages
                  BEGIN {_sync("old", True)} END"""
        row = "new" if event == "UPDATE" else "old"
        yield f"""CREATE TRIGGER recall_after_{event} AFTER {event} ON messages
                  BEGIN {_sync(row, False)} END"""


def install_search(db: sqlite3.Connection) -> None:
    """구형 DB를 제자리에서 한 번 이관한다. 여러 CLI가 동시에 열어도 초기화는 한 번이다."""

    def ready():
        names = {
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE name GLOB 'messages_fts*' OR name GLOB 'recall_*'"
            )
        }
        if not names:
            return False
        required = {
            *_INDEXES,
            "messages_fts_src",
            "recall_insert",
            "recall_before_DELETE",
            "recall_after_DELETE",
            "recall_before_UPDATE",
            "recall_after_UPDATE",
        }
        if not required <= names:
            raise sqlite3.OperationalError("세션 검색 색인 또는 갱신 트리거가 누락됐습니다")
        view = db.execute("SELECT sql FROM sqlite_master WHERE name='messages_fts_src'").fetchone()
        return "$.exclude_recall" in view[0]

    if ready():
        return
    with db:
        db.execute("BEGIN IMMEDIATE")
        if ready():
            return
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='messages_fts_src'").fetchone():
            db.execute("DROP VIEW messages_fts_src")
            db.execute(_SOURCE)
            for table in _INDEXES:
                db.execute(f"INSERT INTO {table}({table}) VALUES('rebuild')")
            return
        if "started_at" not in {row[1] for row in db.execute("PRAGMA table_info(sessions)")}:
            db.execute("ALTER TABLE sessions ADD COLUMN started_at REAL")
        # executescript는 열린 트랜잭션을 먼저 커밋하므로 완전한 SQL 문 단위로 실행한다.
        for statement in _schema():
            db.execute(statement)
