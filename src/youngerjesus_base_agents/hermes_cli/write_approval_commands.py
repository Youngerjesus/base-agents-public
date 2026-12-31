"""사용자 입력만 /memory 승인을 처리한다. 승인 대기와 적용을 구분한다."""

import sqlite3

from .cli_modern_layout import visible


def command(cli, words):
    approval = cli.gate.memory if cli.gate else None
    if not approval:
        cli.emit("error", "현재 모드 또는 권한에서 프로필 기억을 사용할 수 없습니다.")
        return 1
    match words:
        case [] | ["approval"] | ["approval", "on" | "off"]:
            if len(words) == 2:
                approval.set_enabled(words[1] == "on")
            state = "on" if approval.enabled else "off"
            extra = (
                " · 도구 정책 ask로 직접 승인 유지" if cli.gate.policy.tools.get("memory") == "ask" else ""
            )
            cli.emit("info", f"memory.write_approval = {state}{extra}")
            return 0
        case ["pending"]:
            pending = approval.pending()
            cli.emit("info", f"프로필 기억 승인 대기 {len(pending)}건")
            for key, payload in pending.items():
                cli.emit("info", f"{key} · " + visible(approval.describe(payload)))
            return 0
        case ["approve" | "reject" as action, identifier]:
            pending = approval.pending()
            if identifier != "all":
                if identifier not in pending:
                    cli.emit("error", "해당 기억 제안이 없습니다.")
                    return 1
                pending = {identifier: pending[identifier]}
            errors = 0
            for key, payload in pending.items():
                try:
                    approval.resolve(key, payload, approve=action == "approve")
                except (ValueError, OSError, sqlite3.Error) as error:
                    cli.emit("error", f"{key} · 기억 처리 실패 · {error}")
                    errors += 1
            label = "적용" if action == "approve" else "거부"
            cli.emit("info", f"기억 {label} {len(pending) - errors}건 · 실패 {errors}건")
            return int(bool(errors))
        case _:
            cli.emit("error", "사용법 — /memory pending | approve ID/all | reject ID/all | approval [on/off]")
            return 1
