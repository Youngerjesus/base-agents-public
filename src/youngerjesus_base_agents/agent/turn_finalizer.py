"""턴 종료 뒤의 검토 요청을 메인 루프의 실행 신호에 연결한다."""

from .background_review import BackgroundReview
from .review_signals import ReviewScope, ReviewSignals


class TurnFinalizer:
    def __init__(self, review: BackgroundReview, chat):
        self.review = review
        self.switch_session(chat)

    def after_answer(self, conversation):
        if scope := self.signals.due():
            self.start(conversation, scope=scope)

    def start(self, chat, focus="", *, manual=False, scope=ReviewScope.SKILLS):
        if not self.review.start(chat, focus, manual=manual, scope=scope):
            raise ValueError("이미 백그라운드 검토 중입니다")
        if scope.skills:
            self.signals.iterations = 0

    def switch_session(self, chat):
        self.review.cancel()
        self.signals = ReviewSignals(self.review.settings)
        self.signals.restore(chat)
        self.review.status = "idle"
        self.review.scope = None
        self.review.last_result = None
