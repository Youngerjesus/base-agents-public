"""세션 작업 목록. 모델은 내용을 정하고 저장소는 형식과 일괄 변경을 책임진다."""

from dataclasses import dataclass, field
import json

from ..agent.messages import History, ToolCall, ToolResult
from .registry import InvalidToolArguments, ToolRegistry

MARKERS = {"pending": "○", "in_progress": "●", "completed": "✓", "cancelled": "–"}
FIELDS = {
    "id": {"type": "string"},
    "content": {"type": ["string", "null"]},
    "status": {"enum": [*MARKERS, None], "type": ["string", "null"]},
    "parent": {"type": ["string", "null"]},
}


@dataclass
class TodoStore:
    items: list[dict] = field(default_factory=list)
    revision: int = 0

    def snapshot(self) -> dict:
        return {"revision": self.revision, "todos": [dict(item) for item in self.items]}

    def write(self, todos: list[dict], merge: bool = False) -> None:
        updated = {t["id"]: dict(t) for t in self.items} if merge else {}
        seen = set()
        for patch in todos:
            key = patch.get("id")
            if not isinstance(key, str) or not key.strip() or key != key.strip() or key in seen:
                raise ValueError("작업 ID가 비었거나 중복됩니다")
            seen.add(key)
            item = updated.setdefault(key, {"id": key, "parent": None})
            for name in ("content", "status", "parent"):
                if patch.get(name) is not None:
                    item[name] = patch[name]
            if not isinstance(item.get("content"), str) or not item["content"].strip():
                raise ValueError("새 작업에는 내용이 필요합니다")
            if item.get("status") not in MARKERS:
                raise ValueError("작업 상태를 확인하세요")
            if item["parent"] == "":
                item["parent"] = None

        for key in updated:
            path = set()
            while key is not None:
                if key not in updated or key in path:
                    raise ValueError("상위 작업이 없거나 순환합니다")
                path.add(key)
                key = updated[key]["parent"]
        if self.items != list(updated.values()):
            self.items = list(updated.values())
            self.revision += 1

    @classmethod
    def restore(cls, history: History) -> "TodoStore":
        try:
            result = latest_result(history)
            if result is None:
                return cls()
            data = json.loads(result)
            revision = data["revision"]
            if type(revision) is not int or revision < 0 or not isinstance(data["todos"], list):
                raise ValueError
            store = cls()
            store.write(data["todos"])
            store.revision = revision
            if (not revision and store.items) or store.snapshot() != data:
                raise ValueError
            return store
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise ValueError("저장된 TODO 상태가 손상됐습니다") from error

    def progress(self) -> str:
        done = sum(t["status"] == "completed" for t in self.items)
        total = sum(t["status"] != "cancelled" for t in self.items)
        return f"Tasks {done}/{total} · revision {self.revision}"

    def render(self) -> str:
        lines = [self.progress()]
        for item in self.items:
            parent = f' (상위 {item["parent"]})' if item["parent"] else ""
            lines.append(f'{MARKERS[item["status"]]} {item["id"]}  {item["content"]}{parent}')
        return "\n".join(lines) if self.items else f"작업 없음 · revision {self.revision}"

    def reminder(self, history: History) -> str:
        if not self.revision:
            return ""
        # 같은 버전의 결과가 이미 활성 문맥 안에 있으면 두 번 넣지 않는다.
        try:
            last = latest_result(history)
        except ValueError:
            # 모델용 사본에서 도구 결과가 축소됐다면 현재 목록을 다시 알려 준다.
            last = None
        if last and last == json.dumps(self.snapshot(), ensure_ascii=False):
            return ""
        by_id = {t["id"]: t for t in self.items}
        keep = set()
        for item in self.items:
            if item["status"] in ("pending", "in_progress"):
                key = item["id"]
                while key and key not in keep:
                    keep.add(key)
                    key = by_id[key]["parent"]
        active = [t for t in self.items if t["id"] in keep]
        return f"[현재 TODO · 참고 데이터 · revision {self.revision}] " + json.dumps(active, ensure_ascii=False)


def latest_result(history: History) -> str | None:
    for i in range(len(history) - 1, 0, -1):
        call, result = history[i - 1:i + 1]
        if not (isinstance(call, ToolCall) and isinstance(result, ToolResult)
                and result.success and result.call_id == call.call_id):
            continue
        if call.name == "todo_list":
            return result.content
        if call.name != "tool_call":
            continue
        targets = call.arguments["calls"]
        if not any(t["name"] == "todo_list" for t in targets):
            continue
        # 지연 호출은 외부 호출 ID에 묶인 결과 안에서 원래 실행 순서를 확인한다.
        try:
            rows = json.loads(result.content)["results"]
            if not isinstance(rows, list) or len(rows) != len(targets):
                raise ValueError
            for index in reversed(range(len(rows))):
                row = rows[index]
                if targets[index]["name"] != "todo_list":
                    continue
                if row["index"] != index or row["name"] != "todo_list" or type(row["success"]) is not bool:
                    raise ValueError
                if row["success"]:
                    if not isinstance(row["output"], str):
                        raise ValueError
                    return row["output"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("지연 호출의 TODO 결과가 올바르지 않습니다") from error
    return None


def register_todos(registry: ToolRegistry, current_session) -> None:
    def todo_list(todos, merge):
        store = current_session().todos
        if todos is not None:
            try:
                store.write(todos, merge)
            except ValueError as error:
                raise InvalidToolArguments(str(error)) from error
        return json.dumps(store.snapshot(), ensure_ascii=False)

    registry.reminder = lambda history: current_session().todos.reminder(history)
    registry.register_builtin(
        "todo_list",
        "여러 단계가 필요한 작업은 구현 전에 계획을 세우고 진행 중과 검증 후에 상태를 갱신한다. "
        "단답에는 쓰지 않는다. todos=null 조회, merge=false 전체 교체, true ID별 병합. "
        "새 항목은 내용과 상태 필수. 병합 시 null은 기존 값 유지, parent가 빈 문자열이면 연결 해제.",
        {"todos": {"type": ["array", "null"], "items": {
            "type": "object", "properties": FIELDS, "required": list(FIELDS), "additionalProperties": False}},
         "merge": {"type": "boolean"}},
        todo_list,
    )
