"""재고 실습 전용 파일과 검사. JS에 호스트 함수, 파일, 네트워크를 연결하지 않는다."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import stat
from uuid import uuid4

from .registry import ToolRegistry

EDITABLE = ("inventory.js", "batch.js")
READABLE = ("SPEC.md", *EDITABLE)


def state(available, seen=(), **holds):
    return {"available": available, "holds": holds, "seen": list(seen)}


def event(key, kind, order="a", qty=2):
    return {"id": key, "type": kind, "order": order, "qty": qty}


def cases(suite):
    start = state(5)
    held = state(3, ["r"], a=2)
    reserve = event("r", "reserve")
    cancel = event("c", "cancel")
    yield start, reserve, True, held
    yield held, cancel, True, state(5, ["r", "c"])
    yield held, event("s", "ship"), True, state(3, ["r", "s"])
    yield start, event("i", "restock"), True, state(7, ["i"])
    yield held, reserve, True, held
    yield held, event("b", "reserve"), False, held
    yield start, event("b", "reserve", qty=6), False, start
    yield start, event("i", "restock", qty=0), False, start
    yield start, cancel, False, start
    if suite == "all":
        yield start, [], None, start
        yield start, [reserve, reserve, cancel], None, state(5, ["r", "c"])
        yield start, [reserve, event("x", "ship", "b"), cancel], 1, start
        yield held, [cancel, event("b", "reserve", "b", 5)], None, state(0, ["r", "c", "b"], b=5)


def check(source, examples, settings):
    import quickjs

    failures = []
    total = 0
    for total, (initial, operation, outcome, final) in enumerate(examples, 1):
        batch = isinstance(operation, list)
        name = "applyBatch" if batch else "applyEvent"
        expected = {"ok": outcome is None if batch else outcome, "state": final}
        if batch:
            expected["failedAt"] = outcome
        inputs = [initial, operation]
        js = quickjs.Context()
        js.set_memory_limit(settings["test_memory_bytes"])
        js.set_time_limit(settings["test_cpu_seconds"])
        try:
            js.eval(source)
            # JS 밖에서 기대값과 반환값, 호출 뒤 두 입력을 함께 대조한다.
            result = js.eval(f"(() => {{const args={json.dumps(inputs)};"
                             f"return JSON.stringify([{name}(...args),args]);}})()")
            actual = json.loads(result)
            if json.dumps(actual, sort_keys=True) == json.dumps([expected, inputs], sort_keys=True):
                continue
            problem = {"input": inputs, "expected": expected, "actual_and_inputs": actual}
        except (quickjs.JSException, TypeError, ValueError, RecursionError) as error:
            problem = {"error": str(error)}
        failures.append({"case": total, **problem})
    return {"passed": total - len(failures), "total": total, "first_failure": next(iter(failures), None)}


@contextmanager
def coding_tools(root: Path, settings: dict):
    directory = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)

    def read(path):
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, encoding="utf-8") as handle:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("실습에는 링크가 없는 일반 파일만 사용하세요")
            return handle.read()

    def write(path, content):
        read(path)
        temp = "." + uuid4().hex
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
            os.replace(temp, path, src_dir_fd=directory, dst_dir_fd=directory)
        except BaseException:
            os.unlink(temp, dir_fd=directory)
            raise
        return f"{path} 저장 완료"

    def run(suite):
        source = read("inventory.js")
        if suite == "all":
            source += "\n" + read("batch.js")
        return json.dumps(check(source, cases(suite), settings), ensure_ascii=False)

    try:
        if not read("SPEC.md").startswith("# 재고 예약 엔진 · 실습 009"):
            raise ValueError("009 실습 폴더를 지정하세요")
        for filename in EDITABLE:
            read(filename)
        registry = ToolRegistry()
        registry.register_builtin("read_file", "실습 명세 또는 구현 파일을 읽는다.",
                          {"path": {"type": "string", "enum": list(READABLE)}}, read)
        registry.register_builtin("write_file", "실습 파일 하나의 전체 코드를 교체한다. 즉시 저장된다.",
                          {"path": {"type": "string", "enum": list(EDITABLE)}, "content": {"type": "string"}}, write)
        registry.register_builtin("run_tests", "core는 단일 이벤트, all은 배치까지 검사한다. 실패하면 수정 후 재검사한다.",
                          {"suite": {"type": "string", "enum": ["core", "all"]}}, run)
        yield registry
    finally:
        os.close(directory)
