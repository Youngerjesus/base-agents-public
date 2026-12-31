"""새 메시지만 저장한다. 완료한 턴만 다음 모델 호출에 전달한다."""

from dataclasses import dataclass, field
import sqlite3
from uuid import uuid4

from ..hermes_state import SessionDB
from ..tools.todo_tool import TodoStore
from .context_compressor_window import Checkpoint, flatten
from .messages import Answer, History, Message, TurnError


@dataclass
class Conversation:
    store: SessionDB
    session_id: str = field(default_factory=lambda: uuid4().hex)
    turns: dict[str, list[Message]] = field(default_factory=dict)
    last_usage: tuple[int, int, int | None] | None = None
    checkpoint: Checkpoint | None = None
    todos: TodoStore = field(default_factory=TodoStore)
    compression_settings: object = field(default=None, repr=False)
    initial_prompt: tuple[str, str] | None = field(default=None, repr=False)

    @classmethod
    def resume(cls, store: SessionDB, session_id: str | None = None):
        chat = cls(store, *store.resume(session_id))
        chat.checkpoint = store.checkpoint(chat.session_id, chat.completed_ids())
        chat.todos = TodoStore.restore(flatten(chat.completed()))
        return chat

    def completed_ids(self) -> list[str]:
        return [key for key, turn in self.turns.items() if isinstance(turn[-1], Answer)]

    def record(self, turn_id: str, message: Message) -> None:
        self.store.append(self.session_id, turn_id, message, first=not self.turns, prompt=self.initial_prompt)
        self.initial_prompt = None
        self.turns.setdefault(turn_id, []).append(message)

    def completed(self) -> list[History]:
        return [tuple(turn) for turn in self.turns.values() if isinstance(turn[-1], Answer)]

    def with_anchors(self, checkpoint):
        from dataclasses import replace
        from .anchors import build_anchor_index
        if not self.compression_settings:
            return checkpoint
        try:
            index = build_anchor_index(self, checkpoint.head, checkpoint.through,
                                       self.compression_settings.anchor_chars)
        except sqlite3.Error as error:
            raise TurnError("요약의 원문 위치를 확인하지 못했습니다") from error
        return replace(checkpoint, anchors=index)

    def configure_compression(self, settings):
        self.compression_settings = settings
        if self.checkpoint:
            self.checkpoint = self.with_anchors(self.checkpoint)

    def context_turns(self) -> list[History]:
        from .context_compressor_window import project_turn
        return [project_turn(t) for t in self.completed()]

    def context(self) -> History:
        turns = self.context_turns()
        return self.checkpoint.project(turns, self.compression_settings) if self.checkpoint else flatten(turns)

    def adopt(self, checkpoint: Checkpoint, prompt_payload: str | None = None) -> None:
        completed = self.completed_ids()
        checkpoint.validate(len(completed))
        try:
            self.store.save_checkpoint(self.session_id, completed[checkpoint.through - 1], checkpoint, prompt_payload)
        except sqlite3.Error as error:
            raise TurnError("압축 상태 저장 실패 — 기존 문맥을 유지합니다") from error
        self.checkpoint = checkpoint
