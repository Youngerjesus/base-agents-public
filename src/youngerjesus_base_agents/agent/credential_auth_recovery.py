"""같은 경로의 자격 증명이 실제로 교체된 경우 한 번만 재전송한다."""

from threading import Lock
import os

from dotenv import dotenv_values

from .messages import TurnError


class AuthenticationFailed(TurnError):
    pass


class Credentials:
    def __init__(self, path, name, header):
        self.path = path
        self.name = name
        self.header = header
        self.lock = Lock()
        self.generation = 0
        self.deadlines = {}

    def defer(self, model, delay):
        from time import monotonic
        with self.lock:
            self.deadlines[model] = max(self.deadlines.get(model, 0), monotonic() + delay)

    def waiting(self, model):
        from time import monotonic
        with self.lock:
            return self.deadlines.get(model, 0) > monotonic()

    def refresh(self, client, generation):
        with self.lock:
            if self.generation != generation:
                return True
            try:
                values = dotenv_values(self.path, interpolate=False)
                key = (values.get(self.name) or os.getenv(self.name) or "").strip()
            except (OSError, UnicodeError):
                return False
            old = client.headers.get(self.header) if self.header else client.api_key
            if not key or key == old or not key.isascii() or not key.isprintable():
                return False
            if self.header:
                client.headers[self.header] = key
            else:
                client.api_key = key
            self.deadlines.clear()
            self.generation += 1
            return True
