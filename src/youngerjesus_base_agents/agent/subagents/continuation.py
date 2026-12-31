"""부모의 대화 소유권과 실행 조건을 확인하고 같은 자식의 다음 지시를 준비한다."""

import json
from pathlib import Path

from ...tools.registry import InvalidToolArguments
from .resumable import ChildSession


def parent_scope(parent):
    if chat := parent.context.session:
        return chat.store.db, chat.session_id, None
    owner = parent.context.lifecycle
    return owner.db, owner.parent, owner.identifier


def continue_subagent(parent, subagent_id, message):
    if not subagent_id or not message or not message.strip():
        raise InvalidToolArguments("continue에는 자식 ID와 새 지시가 필요합니다")
    db, root_id, owner = parent_scope(parent)
    row = db.execute("""SELECT session_id,tools,run_id,model FROM resumable_subagents
                        WHERE parent_id=? AND subagent_id=?""",
                     (root_id, subagent_id)).fetchone()
    if not row:
        raise InvalidToolArguments("현재 부모 세션에서 재개할 수 있는 자식 ID를 사용하세요")
    data = db.execute("SELECT data FROM subagent_options WHERE session_id=?", (row[0],)).fetchone()
    options = json.loads(data[0]) if data else {}
    if options.get("owner") != owner:
        raise InvalidToolArguments("직접 위임한 자식만 재개할 수 있습니다")
    return ChildSession(Path(db.execute("PRAGMA database_list").fetchone()[2]), root_id,
                        subagent_id, row[3], json.loads(row[1]), prior_run=row[2], session_id=row[0], options=options)
