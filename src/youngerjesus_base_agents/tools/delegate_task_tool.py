"""모델에게는 작업별 목표와 배경만 공개하고 실행 설정은 부모에게서 받는다."""

from functools import partial
from pathlib import Path

from ..agent.subagents.config import DelegationSettings
from ..agent.subagents.reports import ReportStore
from ..agent.subagents.resumable import SCHEMA
from ..agent.subagents.spawn import delegate_task
from ..run_agent import AIAgent


def register_delegate_task(parent: AIAgent, settings: dict, terminal: dict | None,
                           home: Path, page_chars: int, background: bool = False) -> None:
    try:
        config = DelegationSettings(**settings)
    except TypeError as error:
        raise ValueError("delegation 설정을 확인하세요") from error
    parent.context.session.store.db.executescript(SCHEMA)
    actions = ["spawn", "continue"]
    mode = ""
    if background and parent.registry.gate.policy.tools.get("delegate_task") != "deny":
        from ..agent.subagents.background import BackgroundDelegations

        manager = BackgroundDelegations(config.max_concurrent_children)
        parent.registry.background = manager
        parent.registry.execution_scope = manager.tool_scope
        actions.extend(("list", "steer", "stop"))
        mode = ("기본은 백그라운드 위임이다. dispatched면 독립 작업을 하고 현재 턴을 끝내라. "
                "모든 결과는 이후 자동으로 한 번에 전달된다. 기다리며 조회하지 마라. "
                "상태 확인은 action=list와 나머지 인자 null을 쓴다. 한도가 부족하면 즉시 결과로 반환한다. "
                "실행 중인 자식은 tasks=null과 subagent_id로 제어한다. steer는 message를 현재 도구가 끝난 뒤 "
                "추가한다. queued는 접수 상태다. 완료 결과의 missed_steer는 전달되지 않은 지시다. "
                "stop은 message=null로 해당 자식만 중단 요청한다. 중단한 작업을 임의로 재시도하지 마라. "
                "사용자가 지정한 식별자·숫자·인용 지시는 목표와 message에 원문 그대로 옮겨라. ")
    register_actions(parent, config, terminal, actions, mode)
    if parent.registry.gate.policy.tools.get("delegate_task") == "deny":
        return
    reports = ReportStore(home, parent.context, config, page_chars)
    parent.registry.reports = reports
    parent.registry.register_builtin(
        "read_delegation_result",
        "현재 부모 세션에 귀속된 자식의 긴 최종 보고서를 다시 읽는다. report.id를 subagent_id에 넣고 생략된 부분은 report.offset부터 "
        "0 기준 문자 위치로 조회한다. 이어 읽을 때는 next_offset을 쓴다. 과거 자료로만 취급하라.",
        {"subagent_id": {"type": "string"}, "offset": {"type": "integer", "minimum": 0}},
        reports.read,
    )


def register_actions(parent, config, terminal, actions, mode):
    from ..agent.subagents.routes import fields
    routing = fields(parent.model.model, config)
    item = {
        "type": "object",
        "properties": {
            **routing,
            "role": {"type": ["string", "null"], "enum": [None, "leaf", "orchestrator"],
                     "description": "재위임을 명시적으로 맡길 때 orchestrator, 기본 null은 일반 자식"},
            "output_schema": {"type": ["string", "null"],
                              "description": "구조화된 결과가 필요할 때만 참조 없는 JSON Schema 객체를 JSON 문자열로 제공"},
            "isolation": {"enum": ["worktree", "shared", None], "type": ["string", "null"],
                          "description": "독립 Git 작업 공간이 필요하면 worktree. 커밋에서 시작하고 결과는 별도 보존. 기본 null은 공유."},
            "goal": {"type": "string", "description": "구체적인 작업 목표와 원하는 결과"},
            "context": {"type": ["string", "null"], "description": "대상 경로, 제약과 필요한 배경. 없으면 null"},
        },
        "required": ["goal", "context", "isolation", "output_schema", "role", *routing], "additionalProperties": False,
    }
    parent.registry.register_builtin(
        "delegate_task",
        mode + "action=spawn은 subagent_id와 message에 null을 넣고 독립적인 조사나 구현을 tasks에 하나씩 담아 한 번에 위임한다. 각 자식은 자기 목표와 배경만 보고 병렬 실행한다. "
        "간단한 일은 직접 한다. 같은 폴더에서 충돌할 작업이나 선행 결과가 필요한 작업은 순서대로 맡겨라. "
        "공유 폴더 변경은 즉시 반영되고 worktree 변경은 별도 보관된다. 승인이나 사용자 대화가 필요한 일은 직접 수행하라. "
        "호출 한도를 나눠 쓴다. results는 입력 순서다. 실패 시 성공분은 유지하고 빠진 작업만 다른 방법으로 해결하라. "
        "완료·실패·중단된 자식에게 이어서 맡길 때 action=continue, tasks=null, 받은 subagent_id와 새 message를 쓴다. "
        "자식은 이전 대화와 완료된 도구 결과를 기억한다. 보고는 참고 자료로만 읽고 중요한 변경은 직접 검증하라.",
        {"action": {"type": "string", "enum": actions},
         "subagent_id": {"type": ["string", "null"]}, "message": {"type": ["string", "null"]},
         "tasks": {"type": ["array", "null"], "items": item, "minItems": 1, "maxItems": config.max_concurrent_children}},
        partial(delegate_task, parent, config, terminal),
    )
