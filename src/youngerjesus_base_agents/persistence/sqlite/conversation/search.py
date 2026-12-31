"""SQLite 원문 조회. 목록·검색·직접 읽기에 같은 접근 조건을 적용한다."""

from dataclasses import dataclass
import json
import re
import sqlite3

from ....approval.detection.secrets import safe_text
from ...conversation.sessions import Scope


@dataclass(frozen=True)
class Message:
    id: int
    session_id: str
    turn_id: str
    role: str
    tool: str | None
    path: str | None
    body: str
    started_at: float | None


def _expression(query: str):
    """단어·구문을 인용해 경로와 하이픈을 FTS 연산자로 해석하지 않는다."""
    tokens = re.findall(r'"[^"]*"|[^\s"]+', query)
    parts, terms = [], []
    for token in tokens:
        if token in ("AND", "OR", "NOT"):
            if not terms or parts[-1] in ("AND", "OR", "NOT"):
                raise ValueError("검색 연산자 양쪽에 검색어가 필요합니다")
            parts.append(token)
            continue
        word = token.strip('"') if token.startswith('"') else token.removesuffix("*")
        if not word.strip():
            raise ValueError("검색어가 비어 있습니다")
        if parts and parts[-1] not in ("AND", "OR", "NOT"):
            parts.append("AND")
        terms.append(word)
        parts.append(f'"{word}"' + ("*" if token.endswith("*") else ""))
    if not terms or parts[-1] in ("AND", "OR", "NOT"):
        raise ValueError("검색어 또는 연산자를 확인하세요")
    return parts, terms


def _match(query: str, params: dict, substring: bool):
    parts, terms = _expression(query)
    cjk = substring or re.search(r"[가-힣ぁ-ヿ㐀-鿿]", query)
    if (cjk and min(map(len, terms)) < 3) or any(not re.search(r"\w", w) for w in terms):
        # trigram으로 찾을 수 없는 짧은 한글과 기호는 리터럴 부분 문자열로 찾는다.
        clauses = []
        for part in parts:
            if part in ("AND", "OR", "NOT"):
                clauses.append("AND NOT" if part == "NOT" else part)
            else:
                name = f"term{len(clauses)}"
                params[name] = part.removesuffix("*").strip('"').lower()
                clauses.append(
                    "("
                    + " OR ".join(
                        f"instr(lower(coalesce(m.{field},'')), :{name})" for field in ("body", "tool", "path")
                    )
                    + ")"
                )
        return "", "(" + " ".join(clauses) + ")", "m.id DESC"
    table = "messages_fts_trigram" if cjk else "messages_fts"
    params["match"] = " ".join(part.removesuffix("*") if cjk else part for part in parts)
    return f"JOIN {table} ON {table}.rowid=m.id", f"{table} MATCH :match", f"{table}.rank"


class SessionSearch:
    def __init__(self, db: sqlite3.Connection, scope: Scope, current: str, archived: list[str], pruned: list):
        self.db = db
        mode, previous, model, workspace = scope.query_params()
        self.params = dict(
            mode=mode,
            previous=previous,
            model=model,
            workspace=workspace,
            current=current,
            archived=json.dumps(archived),
            pruned=json.dumps(pruned),
        )
        self.source = "FROM messages_fts_src m JOIN sessions s ON s.id=m.session_id"
        # 원문 회수 도구로 읽은 페이지는 해당 부모 세션에만 귀속된다.
        # 027 기존 DB도 같은 조건으로 검색·스크롤·직접 조회를 제한한다.
        self.visible = """
            s.backend IN (:mode,:previous) AND s.model=:model AND s.workspace=:workspace
            AND (m.session_id=:current OR coalesce(m.tool,'') NOT IN ('read_delegation_result','read_tool_result'))
            AND (m.session_id<>:current OR m.turn_id IN (SELECT value FROM json_each(:archived))
                OR (m.role='tool' AND json_array(m.turn_id,m.call_id) IN (SELECT value FROM json_each(:pruned))))
        """

    def recent(self, limit):
        sql = f"""SELECT m.session_id, s.started_at, count(*) {self.source} WHERE {self.visible}
                 AND m.session_id<>:current GROUP BY m.session_id ORDER BY max(m.id) DESC LIMIT :limit"""
        return self.db.execute(sql, self.params | {"limit": limit}).fetchall()

    def messages(self, *, query=None, **filters):
        rows = self._rows(query, **filters)
        if first := next(rows, None):
            yield first
            yield from rows
        elif query and not re.search(r"[가-힣ぁ-ヿ㐀-鿿]", query):
            # PostgreSQL을 같은 붙여 쓴 단어는 unicode61에 경계가 없다.
            # 정상 단어 일치의 순위를 보존하고, 헛돌았을 때만 부분 문자열 검색을 시도한다.
            _, terms = _expression(query)
            if all(len(word) >= 3 and re.search(r"\w", word) for word in terms):
                yield from self._rows(query, substring=True, **filters)

    def _rows(
        self,
        query,
        *,
        sid=None,
        roles=(),
        after=None,
        before=None,
        exclude=(),
        sort=None,
        anchor=None,
        direction=None,
        limit=None,
        substring=False,
    ):
        params = self.params.copy()
        condition = self.visible
        join, order = "", "m.id"
        if sid:
            params["sid"] = sid
            condition += " AND m.session_id=:sid"
        if query:
            join, match, order = _match(query, params, substring)
            condition += f" AND {match} AND m.role IN (SELECT value FROM json_each(:roles))"
            params["roles"] = json.dumps(roles)
            if sort:
                order = "m.id DESC" if sort == "newest" else "m.id"
            if exclude:
                params["excluded"] = json.dumps(exclude)
                condition += " AND m.session_id NOT IN (SELECT value FROM json_each(:excluded))"
            if after is not None:
                params["after"] = after
                condition += " AND s.started_at>=:after"
            if before is not None:
                params["before"] = before
                condition += " AND s.started_at<:before"
        if anchor is not None:
            operator = {"before": "<", "after": ">", None: "="}[direction]
            condition += f" AND m.id {operator} :anchor"
            params["anchor"] = anchor
        if direction == "before":
            order = "m.id DESC"
        sql = f"""SELECT m.id,m.session_id,m.turn_id,m.role,m.tool,m.path,m.body,s.started_at
                  {self.source} {join} WHERE {condition} ORDER BY {order}, m.id DESC"""
        if limit:
            sql += " LIMIT :limit"
            params["limit"] = limit
        for row in self.db.execute(sql, params):
            item = Message(*row)
            if not all(safe_text(str(field)) for field in (item.body, item.tool, item.path)):
                if query:
                    continue
                item = Message(
                    item.id,
                    item.session_id,
                    item.turn_id,
                    item.role,
                    None,
                    None,
                    "[민감 정보 가림]",
                    item.started_at,
                )
            yield item

    def around(self, item: Message, window: int):
        def side(direction):
            return list(self.messages(sid=item.session_id, anchor=item.id, direction=direction, limit=window))

        return side("before")[::-1] + [item] + side("after")
