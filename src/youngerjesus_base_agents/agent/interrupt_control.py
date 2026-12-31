"""동기 메인 턴의 제어 경계. 현재 관측자에만 연결한다."""

from collections.abc import Callable
from dataclasses import dataclass, field

from .messages import Steer
from .turn_observer_lifecycle import current_turn


@dataclass
class TurnControl:
    read: Callable[[], list[str]]
    pending: list[str] = field(default_factory=list)

    def poll(self):
        for line in self.read():
            if line == "/stop":
                self.pending.clear()
                raise KeyboardInterrupt
            self.pending.append(line.removeprefix("/steer ").strip())

    def drain(self, observer):
        self.poll()
        if self.pending:
            steer = Steer("\n".join(self.pending), len(self.pending))
            self.pending.clear()
            observer.emit("MainSteerDelivered", count=steer.count)
            return steer


def poll_stop():
    observer = current_turn.get()
    if observer and observer.control:
        observer.control.poll()
