"""자주 쓰는 명령의 인자를 구분한다. 셸 해석이나 샌드박스를 대체하지 않는다."""

from fnmatch import fnmatchcase
import os
import re
import shlex

from ..context import Decision


def _commands(command):
    lexer = shlex.shlex(command, posix=True, punctuation_chars="();&|<>\n")
    lexer.whitespace_split = True
    lexer.commenters = ""
    lexer.whitespace = " \t\r"
    words = []
    # 줄 경계도 별도 실행 단위로 본다.
    for word in lexer:
        if re.fullmatch(r"[;&|()\n]+", word):
            if words:
                yield words
                words = []
        else:
            words.append(word)
    if words:
        yield words


def _classify(words):
    name = os.path.basename(words[0])
    args = words[1:]
    if name in ("reboot", "shutdown", "halt", "poweroff") or name.startswith("mkfs"):
        return Decision.DENY, "system"
    if name == "dd" and any(a.startswith("of=/dev/") for a in args):
        return Decision.DENY, "device"
    if name == "rm":
        targets = [a for a in args if not a.startswith("-")]
        if any(a and os.path.normpath(a) in ("/", "//", "/*", "///*", "~", "$HOME") for a in targets):
            return Decision.DENY, "system"
        if (len(targets) > 1 or any(c in a for a in targets for c in "*?[")
                or any(a == "--recursive" or re.match(r"^-[^-]*[rR]", a) for a in args)):
            return Decision.ASK, "deletion"
    if name in ("rmdir", "unlink") or (name in ("find", "xargs") and any(
            a == "-delete" or os.path.basename(a) in ("rm", "unlink", "rmdir") for a in args)):
        return Decision.ASK, "deletion"
    if name in ("chmod", "chown", "chgrp"):
        return Decision.ASK, "permissions"
    if name == "git" and ({"clean", "--hard", "--force", "-f", "--force-with-lease", "restore"} & set(args)
                          or any(a.startswith("-") and "f" in a[1:] and not a.startswith("--") for a in args)):
        return Decision.ASK, "git"
    if name in ("sh", "bash", "zsh", "python", "python3", "node", "perl", "ruby") and any(
        a.startswith("-") and ("c" in a or "e" in a) for a in args
    ):
        return Decision.ASK, "inline"
    return Decision.ALLOW, "normal"


def inspect_command(command: str, deny: list[str]) -> tuple[Decision, str]:
    if not command.strip() or "\0" in command:
        return Decision.DENY, "invalid"
    if re.search(r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:", command):
        return Decision.DENY, "system"
    try:
        commands = list(_commands(command))
    except ValueError:
        return Decision.DENY, "invalid"
    decision = Decision.ALLOW, "normal"
    if any(fnmatchcase(command.casefold(), pattern.casefold()) for pattern in deny):
        return Decision.DENY, "command_rule"
    while commands:
        words = commands.pop()
        while len(words) > 1 and (words[0] in ("sudo", "env", "command", "exec", "nohup")
                                  or re.match(r"^\w+=", words[0])):
            words = words[1:]
        name = os.path.basename(words[0])
        if name in ("sh", "bash", "zsh") and len(words) > 2 and re.fullmatch("-[a-zA-Z]*c[a-zA-Z]*", words[1]):
            try:
                commands.extend(_commands(words[2]))
            except ValueError:
                return Decision.DENY, "invalid"
        normalized = " ".join([name, *words[1:]]).casefold()
        if any(fnmatchcase(normalized, pattern.casefold()) for pattern in deny):
            return Decision.DENY, "command_rule"
        kind, reason = _classify(words)
        if kind == Decision.DENY:
            return kind, reason
        if kind == Decision.ASK:
            decision = kind, reason
    return decision
