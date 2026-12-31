"""CLI용 실시간 사건 표시. 요청 인자는 터미널에만 표시한다."""

import json

from .messages import ReadFile, ToolCall


def format_event(row: dict, request: ReadFile | ToolCall | None) -> str:
    event = row["event"]
    if event == "TurnStarted":
        model = row["model"]
        if model.startswith("demo:"):
            model = f"오프라인 모델 대역 ({model.removeprefix('demo:')})"
        detail = model
        if "session_id" in row:
            detail += f' · 세션 {row["session_id"]}'
    elif event in {"TurnCompleted", "TurnFailed"}:
        detail = row["termination_reason"]
    elif event == "ResponseContinuation":
        detail = f'{row["route"]} 이어쓰기 {row["attempt"]}회 · 보존 {row["chars"]}자'
    elif event == "OutputBudgetChanged":
        detail = f'출력 예산 {row["previous"]:,} → {row["tokens"]:,}토큰 · 상한 {row["ceiling"]:,}'
    elif event in {"EmptyResponseRetry", "ToolCallRepair"}:
        detail = f'응답 재요청 {row["attempt"]}회'
    elif event == "CredentialRefreshed":
        detail = f'{row["provider"]} 인증 갱신'
    elif event == "ProviderCooldown":
        detail = f'{row["provider"]} 대기 {row["seconds"]}초'
    elif event == "SummaryChunk":
        detail = f'구간 {row["index"]} · 입력 추정 {row["input_estimate"]:,}/{row["budget"]:,}토큰'
    elif event == "CachePruneDecision":
        action = "축소 보류" if row["deferred"] else "축소"
        detail = f'{action} · 절감 예상 {row["saved"]:,}토큰 · 캐시 영향 추정 {row["affected"]:,}토큰'
    elif event == "PreparedUsed":
        detail = f'완료 {row["through"]}턴까지 사전 요약 재사용'
    elif event == "PreparedDiscarded":
        detail = "대상 변경으로 사전 요약 폐기"
    elif event == "ProviderSwitched":
        detail = f'장애 전환 · {row["provider"]}/{row["model"]}'
    elif event == "ApiRetry":
        detail = f'{row["attempt"]}회 · {row["seconds"]:.1f}초 후 다시 요청'
    elif event == "ToolLoopDetected":
        detail = f'진전 없는 조회 · 주기 {row["period"]} · {row["laps"]}회 이상'
    elif event == "ToolSegment":
        kind = "병렬" if row["mode"] == "parallel" else "순차"
        detail = f'{kind} 실행 · {row["count"]}건'
    elif event == "ToolBatchStarted":
        detail = f'한 응답에서 도구 {row["count"]}건 요청'
    elif event == "DelegationDispatched":
        detail = f'{row["delegation_id"]} · 백그라운드 {row["count"]}건'
    elif event == "DelegationFinished":
        detail = f'{row["turn_id"]} · 자식 모델 {row["model_calls"]}회 · 토큰 {row["input_tokens"]}/{row["output_tokens"]}'
    elif event == "SubagentBatchFinished":
        detail = f'#{row["tool_id"]} · 전체 {row["total"]}건 · 성공 {row["completed"]}건 · 실패 {row["failed"]}건'
    elif event == "SubagentFilesChanged":
        detail = f'위임 중 변경된 파일 {row["count"]}개 · 다시 읽기 필요'
    elif event in {"ToolResultStored", "ToolResultRead"}:
        detail = f'원문 {row["total"]:,}자 · 전달 {row["sent"]:,}자'
    elif event == "ContextRecovered":
        detail = f'{row["source"]} · 추정 입력 {row["before"]:,} → {row["after"]:,}'
    elif event == "SubagentReport":
        detail = f'보고서 {row["status"]} · 전체 {row["total"]:,}자 · 전달 {row["sent"]:,}자'
    elif event == "SubagentControl":
        detail = f'{row["subagent_id"]} · {row["action"]} · {row["status"]}'
    elif event == "SubagentSteerDelivered":
        detail = f'추가 지시 {row["count"]}건 입력에 반영'
    elif event == "SubagentSteerMissed":
        detail = f'{row["subagent_id"]} · 추가 지시 {row["count"]}건 미전달'
    elif event == "SubagentStarted":
        cap = f'최대 {row["max_model_calls"]}회' if row["max_model_calls"] is not None else '반복 상한 없음'
        detail = f'#{row["tool_id"]} · 작업 {row["task_index"] + 1} · {row["subagent_id"]} · {cap}'
        if row.get("resumed"):
            detail += " · 재개"
    elif event == "SubagentFinished":
        detail = (f'#{row["tool_id"]} · {row["subagent_id"]} · {row["status"]} · {row["exit_reason"]}'
                  f' · 모델 {row["api_calls"]}회 · {row["duration_seconds"]:.2f}초')
    elif event == "SubagentEvent":
        child = row["child"]
        if child["event"] == "ToolCallRequested":
            text = f'도구 #{child["tool_id"]} {child["tool"]} 요청'
        elif child["event"] in {"ToolCallCompleted", "ToolCallFailed", "ToolCallSkipped"}:
            text = f'도구 #{child["tool_id"]} {child["error_type"] or "완료"}'
        else:
            text = format_event(child, None).strip()
        return f'    ↳ {row["subagent_id"]} · {text}'
    elif event == "CompressionMemory":
        stage = {"prepare": "압축 전 기억", "boundary": "채택 전 원본 알림", "context": "요약 참고문"}[row["stage"]]
        status = {"missing": "제공자 없음", "unsupported": "v2 미지원", "failed": "처리 실패",
                  "redacted": "비밀 포함으로 제외", "saved": "저장 완료", "notified": "전달 완료"}[row["status"]]
        detail = f"{stage} · {status}"
        if "count" in row:
            detail += f' · {row["count"]}건'
    elif event == "ContextCompressionSkipped":
        detail = f'압축 생략 · 현재 {row["before"]:,} / 압축 후 최소 {row["minimum"]:,} 토큰 (추정)'
    elif event in {"PermissionEvaluated", "ApprovalRequested", "ApprovalResolved",
                   "ExecutionStarted", "ApprovalInvalidated"}:
        detail = f'#{row["tool_id"]}'
        if "reason" in row:
            detail += f' {row.get("decision", "")} · {row["reason"]}'
        if "answer" in row:
            detail += f' {row["answer"]} · 대기 {row["wait_seconds"]:.2f}초'
    elif event == "SkillIndex":
        detail = f'스킬 {row["count"]}개 · 최초 대비 추가·변경 {row["added"]} · 제거 {row["removed"]} · 문제 {row["blocked"]}'
    elif event == "SessionSearch":
        detail = f'#{row["tool_id"]} · {row["mode"]} · {row["count"]}건'
    elif event == "MemoryWrite":
        detail = f'#{row["tool_id"]} · {row["target"]} · {", ".join(row["actions"])} · {row["status"]}'
    elif event == "SkillBatch":
        detail = f'#{row["tool_id"]} · {row["status"]}'
        if "failed_index" in row:
            detail += f' · operations[{row["failed_index"]}]'
        for op in row.get("operations", []):
            detail += f' · {op["action"]} {op["name"]}'
    elif event == "SkillLoaded":
        mode = {"model": "모델 선택", "slash": "직접 지정", "auto": "자동 적용"}[row["mode"]]
        detail = f'{mode} · {row["skill"]} · {row["kind"]}'
        if row["duplicate"]:
            detail += " · 동일 본문 생략"
    elif event == "PromptPrepared":
        detail = f'지침 파일 {row["files"]}건 · 차단 {row["blocked"]}건'
        if row["truncated"]:
            detail += " · 중간 생략"
    elif event == "SubdirectoryHints":
        detail = f'하위 지침 {row["count"]}건 · 차단 {row["blocked"]}건'
    elif event in {"CodeToolRequested", "CodeToolFinished"}:
        state = "요청" if event == "CodeToolRequested" else ("완료" if row["success"] else "실패")
        detail = f'#{row["tool_id"]} · 내부 {row["index"]} {row["tool"]} {state}'
    elif event == "CodeExecuted":
        state = "상태 유실" if row["state_lost"] else ("재사용" if row["reused"] else "새 커널")
        detail = (f'#{row["tool_id"]} · {state} · 실행 {row["execution_count"]} · {row["status"]}'
                  f' · 내부 호출 {row["calls"]}회 · 실패 {row["failures"]}회')
    elif event == "CommandResult":
        detail = f'#{row["tool_id"]} {row["status"]}'
        if row["exit_code"] is not None:
            detail += f' · 종료 코드 {row["exit_code"]}'
        if row["truncated"]:
            detail += " · 출력 일부 생략"
    elif event == "LabVerification":
        state = {"passed": "전체 통과", "partial": "일부 검사만 통과", "failed": "실패",
                 "unverified": "변경 후 미검사"}[row["status"]]
        detail = f'{state} · 저장 {row["writes"]}회 · 검사 {row["checks"]}회'
        if row["corrected"]:
            detail += " · 실패 후 수정 및 재검증"
    elif event == "LabTests":
        detail = f'검사 {row["passed"]}/{row["total"]} 통과'
    elif event == "TodoSnapshot":
        detail = (f'revision {row["revision"]} · 대기 {row["pending"]} · 진행 {row["in_progress"]}'
                  f' · 완료 {row["completed"]} · 취소 {row["cancelled"]}')
    elif event == "ContextLimitExceeded":
        detail = f'입력 추정 {row["estimated_input"]:,} / {row["input_budget"]:,} 토큰'
    elif event == "ContextCompressed":
        detail = f'입력 추정 {row["before"]:,} → {row["after"]:,} 토큰'
    elif event.startswith("ModelCall"):
        detail = f'#{row["model_id"]}'
        if row.get("purpose") == "summary":
            detail += " 문맥 요약"
        if row.get("decision"):
            detail += " " + {"answer": "final_answer", "tool": "tool_call", "summary": "요약"}[row["decision"]]
        if row.get("input_tokens") is not None:
            detail += f' · 토큰 입력 {row["input_tokens"]} · 출력 {row["output_tokens"]}'
    elif request is not None:
        name = "read_file" if isinstance(request, ReadFile) else request.name
        status = {"ToolCallRequested": "요청", "ToolCallCompleted": "완료",
                  "ToolCallFailed": "실패", "ToolCallSkipped": "실행 생략"}[event]
        detail = f'#{row["tool_id"]} {name} {status} [{request.call_id}]'
        if event == "ToolCallRequested":
            args = {"path": str(request.path)} if isinstance(request, ReadFile) else request.arguments
            if name in {"write_file", "patch"}:
                args = {"path": request.arguments.get("path")}
            if name == "terminal":
                args = {"background": args.get("background"), "timeout": args.get("timeout")}
            if name not in {"todo_list", "skill_manage", "memory", "session_search", "delegate_task",
                            "read_delegation_result", "read_tool_result", "execute_code", "tool_call",
                            "tool_search", "tool_describe", "web_search", "web_extract"}:
                detail += " " + json.dumps(args, ensure_ascii=False)
            if row["repeat_of"] is not None:
                detail += f' · #{row["repeat_of"]} 반복'
        elif row["error_type"]:
            detail += f' · {row["error_type"]}'
    else:
        detail = ""
    prefix = "" if event.startswith("Turn") else "  "
    return f"{prefix}[{event}] {detail}"
