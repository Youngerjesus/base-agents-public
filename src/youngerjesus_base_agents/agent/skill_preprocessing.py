"""스킬이 작업 폴더에 있을 때만 셸에서 쓸 수 있는 상대 경로를 제공한다."""


def preprocess_skill_content(body: str, workspace_dir: str | None) -> str:
    # 문서의 명령을 로딩 중에 실행하지 않는다.
    return body.replace("${HERMES_SKILL_DIR}", workspace_dir) if workspace_dir else body
