"""한 턴의 명령만 임의 핸들로 관리한다. 모델은 운영체제 PID를 지정할 수 없다."""

from contextlib import suppress
import os
from selectors import DefaultSelector, EVENT_READ
import signal
import socket
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from ..tools.registry import InvalidToolArguments


class ProcessSession:
    def __init__(self, proc, timeout, output_bytes):
        self.proc = proc
        self.deadline = monotonic() + timeout
        self.limit = output_bytes
        self.status = "running"
        self.output = {"stdout": bytearray(), "stderr": bytearray()}
        self.truncated = False
        self.error = None
        self.reader, self.writer = socket.socketpair()
        self.done = Event()
        self.thread = Thread(target=self._watch, daemon=True)
        self.thread.start()

    def _read(self, selector, pipe, name):
        chunk = os.read(pipe.fileno(), self.limit)
        if not chunk:
            selector.unregister(pipe)
            return
        remaining = self.limit - len(self.output[name])
        self.output[name].extend(chunk[:remaining])
        self.truncated |= len(chunk) > remaining

    def _kill_group(self):
        with suppress(ProcessLookupError):
            os.killpg(self.proc.pid, signal.SIGKILL)

    def _remaining(self):
        return self.deadline - monotonic()

    def _watch(self):
        try:
            with DefaultSelector() as selector:
                selector.register(self.reader, EVENT_READ, "stop")
                for name in self.output:
                    selector.register(getattr(self.proc, name), EVENT_READ, name)
                # 종료한 셸이 파이프를 남긴 자식도 같은 그룹에서 회수한다.
                while self.proc.poll() is None:
                    remaining = self._remaining()
                    if remaining <= 0:
                        self.status = "timeout"
                        break
                    for key, _ in selector.select(min(remaining, 0.1)):
                        if key.data == "stop":
                            self.status = "stopped"
                            break
                        self._read(selector, key.fileobj, key.data)
                    if self.status != "running":
                        break
                self._kill_group()
                self.proc.wait()
                # 종료 직전 파이프에 남은 출력까지 수집한다.
                selector.unregister(self.reader)
                while selector.get_map() and (ready := selector.select(0)):
                    for key, _ in ready:
                        self._read(selector, key.fileobj, key.data)
        except Exception as exc:
            self.error = exc
            self._kill_group()
            self.proc.wait()
        finally:
            self.proc.stdout.close()
            self.proc.stderr.close()
            self.reader.close()
            if self.status == "running":
                self.status = "completed" if self.proc.returncode == 0 else "failed"
            self.done.set()

    def request_stop(self):
        # 실제 회수와 출력 보존은 기존 감독 스레드가 맡는다. 호출자는 기다리지 않는다.
        if not self.done.is_set():
            with suppress(OSError):
                self.writer.send(b"x")

    def result(self, action: str) -> dict:
        if action == "kill":
            self.request_stop()
        if action != "poll":
            self.done.wait()
        done = self.done.is_set()
        if done:
            self.thread.join()
            self.writer.close()
            if self.error:
                raise RuntimeError("명령 결과 수집 실패") from self.error
        return {"status": self.status if done else "running",
                "exit_code": self.proc.returncode if done else None, "truncated": self.truncated,
                **{k: v.decode(errors="replace") for k, v in self.output.items()}}


class ProcessRegistry:
    def __init__(self, environment, output_bytes):
        self.environment = environment
        self.output_bytes = output_bytes
        self.jobs = {}
        self._lock = Lock()
        self._interrupted = False

    def interrupt(self):
        with self._lock:
            self._interrupted = True
            for job in self.jobs.values():
                job.request_stop()

    def launch(self, command, background, timeout):
        handle = uuid4().hex
        with self._lock:
            if self._interrupted:
                raise InvalidToolArguments("중단된 자식의 명령입니다")
            self._start(handle, command, timeout)
        return self.process(handle, "poll" if background else "wait")

    def _start(self, handle, command, timeout):
        proc = self.environment.start(command)
        try:
            self.jobs[handle] = ProcessSession(proc, timeout, self.output_bytes)
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            proc.stdout.close()
            proc.stderr.close()
            raise

    def process(self, session_id, action):
        if session_id not in self.jobs:
            raise InvalidToolArguments("이 턴에서 시작한 명령의 session_id가 필요합니다")
        return {"session_id": session_id, **self.jobs[session_id].result(action)}

    def close(self):
        errors = []
        with self._lock:
            jobs, self.jobs = self.jobs, {}
        for job in jobs.values():
            try:
                job.result("kill")
            except RuntimeError as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("명령 정리 실패", errors)
