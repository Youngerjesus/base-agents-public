"""격리 프로세스에서만 실행한다. 외부 패키지와 부모의 세션 객체를 가져오지 않는다."""

import contextlib
from contextvars import ContextVar
import io
import json
import os
import sys
import traceback
from types import ModuleType

_cell = ContextVar("cell")
_namespace = {"__name__": "__main__"}


class Capture(io.StringIO):
    """출력 폭주로 커널이 끝없이 메모리를 쓰지 않게 한다."""

    def __init__(self, limit):
        super().__init__()
        self.remaining = limit
        self.exceeded = False

    def write(self, text):
        self.remaining -= len(text.encode("utf-8", "replace"))
        if self.remaining < 0:
            self.exceeded = True
            raise OverflowError("출력 수집 한도 초과. 더 작은 결과를 출력하세요.")
        return super().write(text)


def send(message):
    wire.write(json.dumps(message, ensure_ascii=True).encode() + b"\n")
    wire.flush()


def call(name, **arguments):
    send(dict(cell=_cell.get(), kind="rpc", tool=name, arguments=arguments))
    return json.loads(reader.readline())


def read_file(path, offset=1, limit=None):
    return call("read_file", path=path, offset=offset, limit=limit)


def search_files(pattern, target="content", path="."):
    return call("search_files", pattern=pattern, target=target, path=path)


def write_file(path, content):
    return call("write_file", path=path, content=content)


def patch(path, old_string, new_string):
    return call("patch", path=path, old_string=old_string, new_string=new_string)


def terminal(command, timeout=None):
    return call("terminal", command=command, timeout=timeout)


def web_search(query, limit=None):
    return call("web_search", query=query, limit=limit)


def web_extract(urls, char_limit=None):
    return call("web_extract", urls=urls, char_limit=char_limit)


def run_cell(request):
    tools = ModuleType("hermes_tools")
    for fn in (read_file, search_files, write_file, patch, terminal, web_search, web_extract):
        if fn.__name__ in request["tools"]:
            setattr(tools, fn.__name__, fn)
    sys.modules["hermes_tools"] = tools
    capture = Capture(request["output_bytes"])
    token = _cell.set(request["cell"])
    error = ""
    try:
        with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
            exec(compile(request["code"], "<cell>", "exec"), _namespace)
    except BaseException:
        error = traceback.format_exc()
    finally:
        _cell.reset(token)
    if capture.exceeded or len(error.encode("utf-8", "replace")) > request["output_bytes"]:
        error = ""
        capture.exceeded = True
    send(dict(cell=request["cell"], kind="result", output=capture.getvalue(), error=error,
              exceeded=capture.exceeded))


if __name__ == "__main__":
    # 일반 print와 저수준 stdout 쓰기가 통신 프레임에 섞이지 않도록 분리한다.
    reader = os.fdopen(os.dup(0), "rb")
    wire = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdin = io.StringIO()
    for line in reader:
        run_cell(json.loads(line))
