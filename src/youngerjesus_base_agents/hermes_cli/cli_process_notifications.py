"""화면 이벤트 루프에서만 부모의 세션을 읽고 자동 후속 턴을 연다."""

from ..agent.subagents.spawn import add_changes
from ..agent.turn_observer_lifecycle import TurnObserver, observe_turn
from ..approval.gate import Refused
from ..tools.registry import InvalidToolArguments
from ..evals.single_run import Task


def agents_command(cli, args):
    registry = cli.agent.registry
    manager = registry.background if registry else None
    if args and args[0] == "log":
        from ..agent.subagents.live_log import read
        if len(args) > 2 or not registry or not registry.reports:
            cli.emit("error", "위임을 허용한 작업 세션에서 /agents log [자식 ID]를 사용하세요.")
            return 1
        found = False
        for sid, run, at, detail in read(cli.conversation, args[1] if len(args) == 2 else None):
            cli.emit("info", f"{at} UTC · {sid} · {run} · {detail}")
            found = True
        if not found:
            cli.emit("meta", "현재 세션에 해당 자식의 실행 기록이 없습니다.")
            return int(len(args) == 2)
        return 0
    if args:
        if not manager:
            cli.emit("error", "대화형 작업 세션에서만 자식을 제어할 수 있습니다.")
            return 1
        if not (len(args) == 3 and args[0] == "steer" or len(args) == 2 and args[0] == "stop"):
            cli.emit("error", "/agents steer <자식 ID> <추가 지시> 또는 /agents stop <자식 ID>")
            return 1
        action, sid, *text = args
        try:
            # 모델을 호출하지 않아도 위임 도구와 같은 권한 검사·접수·추적 경로를 쓴다.
            with observe_turn(TurnObserver(cli.stream, cli.event)):
                request = {"action": action, "subagent_id": sid, "message": text[0] if text else None}
                registry.execute("delegate_task", request)
                # 같은 화면 스레드에서 통지를 처리하기 전, 승인된 직접 명령만 부모에 전달한다.
                manager.job_for(cli.conversation.session_id, sid).user_controls.append(request)
        except (PermissionError, Refused, InvalidToolArguments) as exc:
            cli.emit("error", f"자식 제어 거부 · {exc}")
            return 1
        finally:
            registry.gate.state.end_turn()
        label = "추가 지시 접수 · 다음 도구 결과 뒤 전달 예정" if action == "steer" else "중단 요청 접수"
        cli.emit("info", f"{sid} · {label}")
        return 0
    rows = manager.list_children(cli.conversation.session_id) if manager else []
    if not rows:
        cli.emit("meta", "진행 중인 백그라운드 위임이 없습니다.")
    for row in rows:
        state = row["status"]
        if row["stop_requested"] and state == "running":
            state = "중단 중"
        if row["accepting_steer"]:
            state += f' · 지시 가능 · 대기 {row["pending_steers"]}건 · 요청 반영 {row["delivered_steers"]}건'
        cli.emit("info", f'{row["subagent_id"]} · {state} · {row["progress"]} · {row["goal"]}')
    if rows:
        cli.emit("meta", "/agents steer <자식 ID> <추가 지시> · /agents stop <자식 ID>")
    return 0


def deliver(cli, job):
    registry = cli.agent.registry
    registry.background.budget = job.budget
    registry.remaining_calls = job.budget.available
    add_changes(job.payload, registry.files, job.before)
    notice = registry.reports.notice(job.identifier, job.payload, job.user_controls)
    results = job.payload["results"]
    stopped = sum(r["status"] == "interrupted" for r in results)
    failed = len(job.ids) - stopped - sum(r["status"] == "completed" for r in results)
    cli.emit("meta", f"위임 완료 · {job.identifier} · 전체 {len(job.ids)}건 · 실패 {failed}건 · 중단 {stopped}건")
    for sid, control in job.controls.items():
        state = control.state()
        sent, missed = state["delivered_steers"], state["missed_steers"]
        if sent or missed:
            cli.emit("error" if missed else "meta", f"{sid} · 추가 지시 · 모델 요청 반영 {sent}건 · 미전달 {missed}건")
    # 명령 해석과 입력 기록을 거치지 않는다. 결과가 도착해도 편집 중인 입력은 그대로 둔다.
    return cli.ask(Task(notice))
