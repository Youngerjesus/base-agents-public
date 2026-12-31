"""모델에 프로그램용 인터페이스를 공개한다. 모델 호출과 재시도 판단은 기존 루프에 남긴다."""

import json

from ..agent.turn_observer_lifecycle import current_turn
from .code_execution_rpc import CellCalls, HELPERS, available
from .code_kernel import SessionKernel, Settings
from .registry import InvalidToolArguments, ToolRegistry


def register_code_execution(registry: ToolRegistry, config):
    try:
        settings = Settings(**config)
    except TypeError as exc:
        raise ValueError("code_execution 설정을 확인하세요") from exc
    kernel = SessionKernel(settings)
    registry.kernel = kernel

    def execute_code(code, reset=False):
        if not code.strip():
            raise InvalidToolArguments("실행할 Python 코드를 입력하세요")
        calls = CellCalls(registry, settings.max_tool_calls)
        data = kernel.execute(code, reset, calls)
        if observer := current_turn.get():
            observer.tool_event("CodeExecuted", status=data["status"], **data["kernel"],
                                calls=calls.count, failures=len(calls.errors))
        return json.dumps(data, ensure_ascii=False)

    helpers = " ".join(HELPERS[n] for n in available(registry))
    registry.register_builtin(
        "execute_code",
        "여러 파일 순회·필터·집계를 격리된 Python 표준 라이브러리로 처리하고 필요한 값만 print한다. "
        "직접 파일 접근·네트워크·셸 불가. from hermes_tools import 함수명. "
        f"{helpers} 실패 시 dict(error). 한 번에 내부 호출 {settings.max_tool_calls}회, {settings.timeout}초. "
        "같은 대화에서 변수와 import는 일반 예외 뒤에도 유지된다. 오류를 확인해 수정하고 "
        "reset=true면 실행 전 초기화한다. 세션 전환·종료·시간 초과 시 상태가 사라진다.",
        {"code": {"type": "string"}, "reset": {"type": "boolean"}}, execute_code)
    return kernel
