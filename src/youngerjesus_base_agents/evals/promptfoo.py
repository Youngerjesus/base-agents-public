"""한 사례를 한 번만 실행하고 Promptfoo가 기록한 점수와 원 관측을 맞춘다."""

import json
import os
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory


def verify_results(rows, observed):
    if len(rows) != len(observed):
        raise ValueError("Promptfoo 결과 누락 또는 중복")
    seen = set()
    for row in rows:
        raw = row.get("response", {}).get("output")
        if not isinstance(raw, str) or row.get("error") and not row.get("gradingResult"):
            raise ValueError("Promptfoo provider 실행 오류")
        record = json.loads(raw)
        ticket = record["ticket"]
        if (ticket in seen or observed.get(ticket) != record or row["prompt"]["raw"] != ticket
                or row["success"] is not record["passed"]):
            raise ValueError("Promptfoo 결과와 실행 기록 불일치")
        seen.add(ticket)


def run(folder, variants, cases, execute, budget):
    folder.mkdir()
    # 프로젝트 폴더의 npm 설정, .env, 모델 키와 사용자 세션을 전달하지 않는다.
    config = {
        "prompts": [version + " {{case}}" for version in variants],
        "providers": [{"id": "file://" + str(Path(__file__).with_name("promptfoo_provider.py").resolve()),
                       "config": {"pythonExecutable": sys.executable}}],
        "tests": [{"vars": {"case": case.id}, "metadata": {"group": case.group}} for case in cases],
        "defaultTest": {"assert": [{"type": "javascript", "value": "JSON.parse(output).passed === true"}]},
    }
    (folder / "promptfooconfig.json").write_text(json.dumps(config, indent=2))
    command = ["npx", "--offline", "--yes", "promptfoo@0.122.2", "eval", "-c", "promptfooconfig.json",
               "--no-cache", "--no-share", "--no-write", "--max-concurrency", "1",
               "-o", "results.json", "-o", "report.html"]
    expected = {v + " " + c.id: (v, c) for v in variants for c in cases}
    observed = {}
    with TemporaryDirectory(dir="/tmp") as tmp, socket.socket(socket.AF_UNIX) as channel, \
            DefaultSelector() as selector, (folder / "promptfoo.log").open("w") as log:
        address = tmp + "/provider"
        channel.bind(address)
        channel.listen()
        selector.register(channel, EVENT_READ)
        env = dict(PATH=os.environ["PATH"], HOME=tmp, HERMES_EVAL_SOCKET=address,
                   npm_config_cache=os.environ.get("npm_config_cache", str(Path.home() / ".npm")),
                   PROMPTFOO_DISABLE_TELEMETRY="1", PROMPTFOO_DISABLE_UPDATE="1",
                   PROMPTFOO_PYTHON=sys.executable, PROMPTFOO_CONFIG_DIR=tmp,
                   PROMPTFOO_PYTHON_TIMEOUT_MS=str(int(budget.remaining() * 1000)))
        process = subprocess.Popen(command, cwd=folder, env=env, stdout=log, stderr=log,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            while process.poll() is None:
                if not selector.select(min(0.25, budget.remaining())):
                    continue
                with channel.accept()[0] as connection:
                    connection.settimeout(budget.remaining())
                    with connection.makefile("rb") as stream:
                        ticket = stream.read().decode()
                    if ticket not in expected or ticket in observed:
                        raise ValueError("알 수 없거나 중복된 평가 요청")
                    version, case = expected[ticket]
                    record = execute(version, case, folder)
                    observed[ticket] = dict(record, ticket=ticket)
                    connection.sendall(json.dumps(observed[ticket]).encode())
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
    if (process.returncode not in (0, 100) or set(observed) != expected.keys()
            or not (folder / "results.json").is_file() or not (folder / "report.html").is_file()):
        raise ValueError(f"Promptfoo 실행 실패, {folder / 'promptfoo.log'} 확인")
    rows = json.loads((folder / "results.json").read_text())["results"]["results"]
    verify_results(rows, observed)
    return {v: [observed[v + " " + case.id] for case in cases] for v in variants}
