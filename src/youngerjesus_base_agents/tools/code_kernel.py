"""한 CLI 대화의 Python 프로세스. 익명 파이프에서 셀과 내부 도구 요청을 순차 처리한다."""

from dataclasses import dataclass
import json
import os
import select
from threading import Lock
from time import monotonic
from uuid import uuid4

from .code_execution_env import spawn_kernel


@dataclass(frozen=True)
class Settings:
    timeout: int
    max_tool_calls: int
    output_bytes: int

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.timeout, self.max_tool_calls, self.output_bytes)):
            raise ValueError("code_execution의 실행 시간·호출 수·출력 바이트는 양의 정수여야 합니다")


def _wait(stream, deadline, *, writing=False):
    left = deadline - monotonic()
    if left > 0:
        r, w, _ = select.select([] if writing else [stream], [stream] if writing else [], [], left)
        if r or w:
            return
    raise TimeoutError


def exchange(proc, request, deadline, frame_limit):
    # 큰 원장도 한 번에 써지지 않는다. 읽기와 쓰기 모두 같은 마감 시각을 적용한다.
    data = memoryview((json.dumps(request, ensure_ascii=False) + "\n").encode())
    while data:
        _wait(proc.stdin, deadline, writing=True)
        size = proc.stdin.write(data)
        if size:
            data = data[size:]
    buf = bytearray()
    while True:
        _wait(proc.stdout, deadline)
        chunk = proc.stdout.read(65536)
        if not chunk:
            raise BrokenPipeError
        buf.extend(chunk)
        if len(buf) > frame_limit:
            raise ValueError("커널 응답 크기 초과")
        if b"\n" in chunk:
            message = json.loads(buf)
            if not isinstance(message, dict):
                raise ValueError("커널 응답 형식 오류")
            return message


class SessionKernel:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.proc = None
        self.count = 0
        self.lock = Lock()

    def close(self):
        proc, self.proc = self.proc, None
        if proc is not None:
            with proc:
                if proc.poll() is None:
                    proc.kill()
        self.count = 0

    def execute(self, code, reset, calls):
        with self.lock:
            return self._run(code, reset, calls)

    def _run(self, code, reset, calls):
        started = monotonic()
        if reset:
            self.close()
        lost = self.proc is not None and self.proc.poll() is not None
        if lost:
            self.close()
        reused = self.proc is not None
        cell = uuid4().hex
        count = self.count + 1
        output = error = ""
        status = "error"
        try:
            if self.proc is None:
                self.proc = spawn_kernel()
                os.set_blocking(self.proc.stdin.fileno(), False)
            self.count = count
            output, error = self._communicate(cell, code, calls, started + self.settings.timeout)
            status = "error" if error else "ok"
        except TimeoutError:
            status, error = "timeout", "Python 실행 시간 초과. 커널 상태를 폐기했습니다."
            self.close()
        except OverflowError as exc:
            error = f"{exc} 커널 상태를 폐기했습니다."
            self.close()
        except PermissionError:
            self.close()
            raise
        except (OSError, ValueError, RecursionError):
            error = "격리된 Python 커널 시작 또는 통신 실패. 상태를 폐기했습니다."
            self.close()
        except BaseException:
            self.close()
            raise
        return dict(status=status, output=output, error=error, tool_calls_made=calls.count,
                    tool_errors=calls.errors, duration_seconds=round(monotonic() - started, 3),
                    kernel=dict(reused=reused, execution_count=count, state_reset=reset,
                                state_lost=lost or self.proc is None))

    def _communicate(self, cell, code, calls, deadline):
        limit = self.settings.output_bytes
        request = dict(cell=cell, code=code, tools=calls.tools, output_bytes=limit)
        # UTF-8 바이트 하나가 JSON에서 최대 6바이트. stdout과 traceback, 헤더를 수용한다.
        while True:
            reply = exchange(self.proc, request, deadline, 12 * limit + 65536)
            if reply.get("cell") != cell:
                raise PermissionError("현재 실행의 요청이 아닙니다")
            if reply.get("kind") == "result":
                values = reply.get("output"), reply.get("error")
                if not all(isinstance(v, str) and len(v.encode()) <= limit for v in values):
                    raise ValueError("잘못된 실행 결과")
                if reply.get("exceeded"):
                    return values[0], "출력 수집 한도를 초과했습니다. 초과분은 저장되지 않았습니다. 더 작은 결과를 출력하세요."
                return values
            if reply.get("kind") != "rpc":
                raise ValueError("잘못된 커널 메시지")
            request = calls.dispatch(reply.get("tool"), reply.get("arguments"))
