"""압축을 준비하는 한 세션의 기억 제공자 계약."""

from abc import ABC, abstractmethod

PRE_COMPRESS_CHECKPOINT_API_VERSION = 2


class MemoryProvider(ABC):
    name: str
    # v2 이상은 on_pre_compress가 정상 반환하기 전에 직접 근거를 영속화한다.
    pre_compress_checkpoint_api_version = 1

    @abstractmethod
    def on_pre_compress(self, messages: list[dict]) -> str:
        """요약 참고문을 반환한다. 빈 문자열도 성공이며 저장 실패는 예외로 알린다."""

    def on_session_end(self, messages: list[dict]) -> None:
        """채택 직전 압축 전 원본으로 남은 추출 작업을 마칠 수 있다."""

    def checkpoint_count(self) -> int | None:
        """보관한 직접 근거의 수를 알 수 있는 제공자만 보고한다."""
        return None
