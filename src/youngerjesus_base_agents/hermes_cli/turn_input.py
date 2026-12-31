"""대화 실행 중 완성된 제어 명령만 소비하고 나머지 키는 입력기로 돌려준다."""

import select

from prompt_toolkit.keys import Keys


class TurnInput:
    def __init__(self, app):
        self.app = app
        self.line = []
        self.deferred = []

    def read(self):
        commands = []
        try:
            fd = self.app.input.fileno()
        except NotImplementedError:
            return []
        if not select.select([fd], [], [], 0)[0]:
            return []
        for key in self.app.input.read_keys():
            if key.key == Keys.ControlC:
                commands.append("/stop")
                self.line.clear()
            elif key.key == Keys.Enter:
                text = "".join(k.data for k in self.line).strip()
                if text == "/stop" or text.startswith("/steer ") and "\n" not in text:
                    commands.append(text)
                else:
                    self.deferred.extend([*self.line, key])
                self.line.clear()
            elif key.key == Keys.Backspace and self.line:
                self.line.pop()
            else:
                self.line.append(key)
        return commands

    def restore(self):
        keys = self.deferred + self.line
        if keys:
            processor = self.app.key_processor
            processor.feed_multiple(keys)
            # 자동 후속 턴은 키 처리기 바깥에서 실행된다. 다음 키가 없어도 복원한 입력을 처리한다.
            if self.app.loop and not self.app.is_done:
                self.app.loop.call_soon(lambda: None if self.app.is_done else processor.process_keys())
