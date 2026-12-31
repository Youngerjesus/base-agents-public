"""직접 공개할 명세와 이번 요청에서 검색할 도구를 구분한다."""

from dataclasses import dataclass

from .tool_search_catalog import build_catalog, listing

BRIDGE = {"tool_search", "tool_describe", "tool_call"}


@dataclass(frozen=True)
class Discovery:
    enabled: str
    defer_tools: list[str]
    max_tokens: int
    window_fraction: float
    default_limit: int
    max_limit: int
    max_calls: int

    def __post_init__(self):
        if (self.enabled not in ("auto", "on", "off") or not isinstance(self.defer_tools, list)
                or any(not isinstance(n, str) or not n or n in BRIDGE for n in self.defer_tools)
                or type(self.window_fraction) not in (int, float) or not 0 < self.window_fraction <= 1
                or any(type(n) is not int or n < 1 for n in
                       (self.max_tokens, self.default_limit, self.max_limit, self.max_calls))
                or self.default_limit > self.max_limit):
            raise ValueError("tools.tool_search 설정을 확인하세요")


def classify_tools(definitions, settings):
    if not settings or settings.enabled == "off":
        return definitions, {}
    names = set(settings.defer_tools)
    return ([t for t in definitions if t["name"] not in names],
            build_catalog(t for t in definitions if t["name"] in names))


def assemble_tool_defs(definitions, settings, limits):
    direct, catalog = classify_tools(definitions, settings)
    if not catalog:
        return definitions, {}
    budget = min(settings.max_tokens, int(limits.window * settings.window_fraction))
    _, text = listing(catalog, limits.estimate, budget)

    def definition(name, description, properties, strict=True):
        return {"type": "function", "name": name, "description": description, "strict": strict,
                "parameters": {"type": "object", "properties": properties, "required": list(properties),
                               "additionalProperties": False}}

    strings = {"type": "array", "items": {"type": "string"}, "minItems": 1}
    direct.extend([
        definition("tool_search", "현재 지연 도구 검색. 인자는 tool_describe로 확인하고 tool_call로 실행한다.\n" + text,
                   {"queries": strings, "limit": {"type": ["integer", "null"], "minimum": 1,
                                                   "maximum": settings.max_limit}}),
        definition("tool_describe", "이름별 전체 입력 명세 조회. 이름과 인자를 이미 알면 생략 가능하다.",
                   {"names": strings}),
        definition("tool_call", "지연 도구를 실행한다. arguments는 명세에 맞춘 JSON 객체다. 이름은 정확히 쓴다.",
                   {"calls": {"type": "array", "minItems": 1, "maxItems": settings.max_calls,
                              "items": {"type": "object", "required": ["name", "arguments"],
                                        "additionalProperties": False, "properties": {
                                            "name": {"type": "string"}, "arguments": {"type": "object"}}}}},
                   strict=False),
    ])
    return direct, catalog
