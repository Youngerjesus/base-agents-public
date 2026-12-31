"""Promptfoo Python provider. 비밀과 채점 자료는 상위 실행기에만 남는다."""

import json
import os
import socket


def call_api(prompt, options, context):
    with socket.socket(socket.AF_UNIX) as connection:
        connection.connect(os.environ["HERMES_EVAL_SOCKET"])
        connection.sendall(prompt.encode())
        connection.shutdown(socket.SHUT_WR)
        with connection.makefile("rb") as stream:
            result = json.load(stream)
    return {"output": json.dumps(result, ensure_ascii=False)}
