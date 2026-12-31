"""한 자식 실행의 지시와 중단 신호. 소유권과 수명은 CLI의 위임 관리자가 맡는다."""

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event, Lock

from ...approval.detection.secrets import safe_text
from ...tools.registry import InvalidToolArguments
from ..messages import Steer, TurnError
from ..turn_observer_lifecycle import current_turn


@dataclass
class ChildControl:
    run_id: str
    cancel_commands: Callable | None = None
    _lock: Lock = field(default_factory=Lock)
    _pending: list[str] = field(default_factory=list)
    _stopped: Event = field(default_factory=Event)
    _closed: bool = False
    _delivered: int = 0
    _missed: int = 0

    def state(self):
        with self._lock:
            return {"run_id": self.run_id, "accepting_steer": not (self._stopped.is_set() or self._closed),
                    "stop_requested": self._stopped.is_set(), "pending_steers": len(self._pending),
                    "delivered_steers": self._delivered, "missed_steers": self._missed}

    def request(self, action, sid, message):
        if action == "steer":
            if not message or not message.strip() or not safe_text(message):
                raise InvalidToolArguments("steer에는 비밀 정보가 없는 지시가 필요합니다")
        elif action != "stop" or message is not None:
            raise InvalidToolArguments("stop에는 자식 ID만 지정하세요")
        with self._lock:
            if self._closed or self._stopped.is_set():
                raise InvalidToolArguments("이미 종료 또는 중단 중인 자식입니다. 완료 결과를 확인하세요")
            if action == "steer":
                self._pending.append(message.strip())
                status = "queued"
            else:
                self._stopped.set()
                status = "interrupt_requested"
            result = dict(action=action, subagent_id=sid, run_id=self.run_id, status=status)
            if observer := current_turn.get():
                observer.tool_event("SubagentControl", **result)
        if action == "stop" and self.cancel_commands:
            self.cancel_commands()
        return result

    def wait_stop(self, delay):
        return self._stopped.wait(delay)

    def change_run(self, run_id):
        with self._lock:
            self.run_id = run_id

    def check(self):
        if self._stopped.is_set():
            raise TurnError("자식 실행 중단 요청")

    def pending(self):
        # 문맥을 준비할 때는 읽기만 한다. 압축·문맥 검사 실패 시 미전달 지시를 회수한다.
        with self._lock:
            self.check()
            if self._pending:
                return Steer("\n".join(self._pending), len(self._pending))

    def deliver(self, steer, record):
        with self._lock:
            self.check()
            record(steer)
            del self._pending[:steer.count]
            self._delivered += steer.count
        if observer := current_turn.get():
            observer.emit("SubagentSteerDelivered", count=steer.count)

    def close(self):
        with self._lock:
            self._closed = True
            pending, self._pending = self._pending, []
            self._missed += len(pending)
            return self._stopped.is_set(), pending
