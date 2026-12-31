"""실습 턴의 검증 근거를 집계한다. 답변이나 다음 도구를 대신 선택하지 않는다."""

from dataclasses import dataclass


@dataclass
class LabVerification:
    writes: int = 0
    checks: int = 0
    first_failed_at: int | None = None
    status: str = "unverified"

    def changed(self) -> None:
        self.writes += 1
        self.status = "unverified"

    def observe(self, suite: str, passed: int, total: int) -> None:
        self.checks += 1
        if passed != total or total == 0:
            if self.first_failed_at is None:
                self.first_failed_at = self.writes
            self.status = "failed"
        elif suite == "all":
            self.status = "passed"
        elif self.status == "unverified":
            self.status = "partial"

    def report(self) -> dict:
        return dict(status=self.status, writes=self.writes, checks=self.checks,
                    corrected=self.first_failed_at is not None and self.writes > self.first_failed_at
                    and self.status == "passed")
