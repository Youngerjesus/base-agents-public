"""시작 모드로 등록된 도구에서 금지한 도구만 뺀다."""

TOOLSETS = {
    "web": {"web_search", "web_extract"},
    "search": {"web_search"},
    "results": {"read_tool_result"},
    "memory": {"memory"},
    "read_only": {"read_file", "search_files"},
    "files": {"read_file", "search_files", "write_file", "patch"},
    "code_execution": {"execute_code"},
    "terminal": {"terminal", "process_manage"},
    "state": {"session_search", "todo_list"},
    "skills": {"skills_list", "skill_view", "skill_manage"},
    "delegation": {"delegate_task", "read_delegation_result"},
    "lab": {"run_tests"},
}
# 복합 도구 묶음은 현재 등록된 도구를 고르기 전에 먼저 펼친다.
BUNDLES = {"workspace": ("files", "terminal", "web", "state", "memory", "skills", "delegation")}
KNOWN = set.union(*TOOLSETS.values()) | {"clarify", "process", "tool_search", "tool_describe", "tool_call"}


def select_tools(definitions, rules):
    return [tool for tool in definitions if rules.get(tool["name"]) != "deny"]
