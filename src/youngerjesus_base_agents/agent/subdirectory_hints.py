"""성공한 호출에서 새로 방문한 작업 폴더의 지침을 도구 출력과 함께 전달한다."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import shlex

from ..tools.builtin.files.tool import _relative
from ..tools.registry import ToolRegistry
from .messages import History, ToolCall, ToolResult
from .prompt_builder import AGENTS, CLAUDE
from .turn_observer_lifecycle import current_turn


def _folders(call: ToolCall, result: ToolResult) -> list[Path]:
    if call.name in {"read_file", "write_file", "patch", "search_files"}:
        target = Path(call.arguments["path"])
        if call.name != "search_files":
            target = target.parent
    elif call.name == "terminal":
        data = json.loads(result.content)
        if data.get("exit_code") != 0 or data.get("status") != "completed":
            return []
        try:
            lexer = shlex.shlex(call.arguments["command"], posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            tokens = list(lexer)
        except ValueError:
            return []
        # 직접 cd로 시작하는 명령만 추적한다. 임의 셸 스크립트의 실행 경로는 추측하지 않는다.
        if len(tokens) < 2 or tokens[0] != "cd":
            return []
        target = Path(tokens[1])
    else:
        return []
    try:
        _relative(str(target))
    except ValueError:
        return []
    return [*reversed(target.parents), target]


def attach_hints(registry: ToolRegistry, history: History, call: ToolCall, result: ToolResult) -> ToolResult:
    builder, base = registry.prompt_builder, registry.prompt
    if not result.success or not builder or not base:
        return result
    folders = _folders(call, result)
    if not folders:
        return result
    seen = base.sources + base.hints(history)
    loaded = {Path(s.path).parent for s in seen if s.path != "프로필/SOUL.md"}
    texts = {s.text for s in seen if s.text}
    hints = []
    for folder in folders:
        if not folder.parts or folder in loaded or folder == builder.start or folder in builder.start.parents:
            continue
        source = builder.first(folder, AGENTS + CLAUDE)
        if source and source.text not in texts:
            hints.append(asdict(source))
            if source.text:
                texts.add(source.text)
    if not hints:
        return result
    if observer := current_turn.get():
        observer.tool_event("SubdirectoryHints", count=len(hints), blocked=sum(not s["text"] for s in hints))
    return replace(result, hints=hints, prompt_revision=base.revision)


def tool_output(row: ToolResult, registry: ToolRegistry | None) -> str:
    if registry and registry.prompt and row.hints and row.prompt_revision == registry.prompt.revision:
        sources = [h for h in row.hints if h["text"]]
        if sources:
            # 사용자 파일과 하네스가 붙인 지침의 출처를 구분한다.
            return json.dumps({"tool_output": row.output, "subdirectory_instructions": sources},
                              ensure_ascii=False)
    return row.output
