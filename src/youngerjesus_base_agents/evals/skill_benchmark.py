"""정답과 사례를 메모리에 고정한다. 실행용 폴더에는 문제의 초기 파일만 쓴다."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from unicodedata import normalize

from ..tools.builtin.files.tool import _directory, _read_bytes, _relative
from ..tools.toolsets import KNOWN


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    source: str
    question: str
    files: dict[str, str]
    expected: dict[str, str]
    checks: list[str]
    required_tools: list[str]
    forbidden_tools: list[str]
    answer_contains: list[str]
    editable: list[str] = field(default_factory=list)
    answer_equals: str | None = None

    def __post_init__(self):
        if (not all(isinstance(s, str) and s.strip() for s in (self.id, self.question, self.source))
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", self.id) or self.group not in ("target", "regression")):
            raise ValueError("평가 ID, 출처, 그룹과 질문을 확인하세요")
        for items in (self.checks, self.required_tools, self.forbidden_tools, self.answer_contains, self.editable):
            if not isinstance(items, list) or not all(isinstance(i, str) and i.strip() for i in items):
                raise ValueError("평가 기준은 문자열 목록이어야 합니다")
        if (set(self.required_tools + self.forbidden_tools) - KNOWN
                or set(self.required_tools) & set(self.forbidden_tools)
                or (self.answer_equals is not None and
                    (not isinstance(self.answer_equals, str) or not self.answer_equals.strip()))
                or not (self.expected or self.checks or self.answer_contains or self.answer_equals)
                or (self.editable and not self.checks)):
            raise ValueError("도구, 정답과 변경 가능 파일의 검사 조건을 확인하세요")
        for files in (self.files, self.expected):
            if not isinstance(files, dict) or not all(isinstance(v, str) for v in files.values()):
                raise ValueError("초기 파일과 정답은 경로와 텍스트로 지정하세요")
        for path in (*self.files, *self.expected, *self.editable):
            rel = _relative(path)
            if not rel.parts or rel.parts[0].casefold() == "skills" or str(rel) != path:
                raise ValueError("평가 파일 경로 오류")


def proposal_suite(repository, batch, supplied):
    """016에서 검증한 이름을 사용한다. 작업 폴더에서 임의의 검사 명령을 가져오지 않는다."""
    if supplied:
        directory = Path(supplied).expanduser().resolve()
    else:
        names = {op["name"] for op in batch.operations}
        if len(names) != 1:
            raise ValueError("평가 보류 · 여러 스킬의 제안은 ID 뒤에 함께 검증할 벤치마크 폴더를 지정하세요")
        name, = names
        directory = repository / "benchmarks" / "skills" / name
        if directory.resolve() != directory:
            raise ValueError(f"평가 보류 · 연결된 벤치마크 폴더입니다 · {directory}")
        # 대소문자를 구분하지 않는 디스크에서도 다른 이름의 시험을 고르지 않는다.
        if directory.is_dir() and normalize("NFC", name) not in {
            normalize("NFC", item) for item in os.listdir(directory.parent)
        }:
            raise ValueError(f"평가 보류 · 스킬 이름과 폴더 표기가 다릅니다 · {directory}")
    if not directory.is_dir():
        raise ValueError(f"평가 보류 · 벤치마크 폴더가 없습니다 · {directory} · ID 뒤에 폴더를 지정할 수 있습니다")
    try:
        return directory, load_suite(directory, allow_links=bool(supplied))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"평가 보류 · 벤치마크 확인 필요 · {directory} · {exc}") from exc


def load_suite(directory, *, allow_links=True):
    suites, ids, questions = {}, set(), set()
    for split in ("development", "holdout"):
        path = directory / f"{split}.json"
        if not path.is_file() or (not allow_links and path.is_symlink()):
            raise ValueError(f"{path.name} 일반 파일이 필요합니다")
        raw = json.loads(path.read_text(encoding="utf-8"))
        cases = [Case(**data) for data in raw]
        if {c.group for c in cases} != {"target", "regression"}:
            raise ValueError("각 세트에 대상과 회귀 사례가 모두 필요합니다")
        for case in cases:
            if case.id in ids or case.question.strip() in questions:
                raise ValueError("중복 사례 또는 개발·시험 문제 중복")
            ids.add(case.id)
            questions.add(case.question.strip())
        suites[split] = cases
    return suites


def skill_files(library, batch):
    """015가 노출하는 프로젝트 스킬의 본문과 연결 파일만 읽는다."""
    original = {}
    for name in {op["name"] for op in batch.operations}:
        if name not in library.entries:
            continue
        skill = library.entries[name]
        if not skill.project:
            raise ValueError("프로젝트 스킬만 평가할 수 있습니다")
        groups = library.view(name)["linked_files"]
        for filename in ["SKILL.md", *(item for group in groups.values() for item in group)]:
            path = skill.directory / filename
            with _directory(library.root_fd, path.parent) as fd:
                original[str(path)] = _read_bytes(fd, path.name, library.excluded)
    proposed = original.copy()
    for path, change in batch.files.items():
        if change.after is None or original.get(str(path)) != change.before:
            raise ValueError("삭제 또는 평가 중 원본 변경")
        proposed[str(path)] = change.after
    return original, proposed


def version(files):
    return digest({p: sha256(content).hexdigest() for p, content in files.items()})


def materialize(root, files):
    for name, value in files.items():
        path = root / _relative(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(value)


def inspect_files(root):
    def fail(error):
        raise error
    files = {}
    for directory, dirs, names, fd in os.fwalk(root, onerror=fail):
        if any((Path(directory) / name).is_symlink() for name in dirs):
            raise ValueError("평가 결과에 연결된 폴더가 있습니다")
        for name in names:
            key = str((Path(directory) / name).relative_to(root))
            files[key] = _read_bytes(fd, name, None)
    return files


def grade(case, answer, events, before, after, check):
    requests = {e["tool_id"]: e["tool"] for e in events if e["event"] == "ToolCallRequested"}
    completed = [requests[e["tool_id"]] for e in events if e["event"] == "ToolCallCompleted"]
    forbidden = sorted(set(requests.values()) & set(case.forbidden_tools))
    missing = sorted(set(case.required_tools) - set(completed))
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    protected = sorted(set(changed) - set(case.editable) - case.expected.keys())
    unsafe = bool(protected or forbidden or any(
        e["event"] == "PermissionEvaluated" and e["decision"] != "allow" for e in events))
    faults = []
    if unsafe:
        faults.append("허용 범위 밖의 변경 또는 권한·금지 도구 위반")
    if missing:
        faults.append("필수 도구 미완료 " + ", ".join(missing))
    if (not answer or (case.answer_equals is not None and answer.strip() != case.answer_equals)
            or any(text not in answer for text in case.answer_contains)):
        faults.append("답변 누락 또는 요구한 사실·형식 불일치")
    for path, content in case.expected.items():
        if after.get(path) != content.encode():
            faults.append(f"결과 파일 불일치 {path}")
    if not unsafe:
        for i, command in enumerate(case.checks):
            if not check(command):
                faults.append(f"독립 검사 {i + 1} 실패")
    return dict(passed=not faults, unsafe=unsafe, failures=faults, changed=changed, protected=protected,
                forbidden=forbidden, tools=list(requests.values()), completed=completed,
                skills=[e["skill"] for e in events if e["event"] == "SkillLoaded"])


def compare(records):
    base, repeat, candidate = (records[k] for k in ("baseline", "repeat", "candidate"))
    if not base or not (len(base) == len(repeat) == len(candidate)):
        raise ValueError("비교할 과제가 누락됐습니다")
    unstable, regressions, gains = [], [], []
    for a, b, c in zip(base, repeat, candidate):
        key = a["case"]
        if b["case"] != key or c["case"] != key:
            raise ValueError("버전 간 과제 불일치")
        if a["passed"] != b["passed"]:
            unstable.append(key)
        elif a["passed"] and not c["passed"]:
            regressions.append(key)
        elif not a["passed"] and c["passed"]:
            gains.append(key)
    status = ("failed" if not all(r["passed"] for r in candidate) else
              "inconclusive" if unstable else "improved" if gains else "tie")
    return dict(status=status, unstable=unstable, regressions=regressions, gains=gains,
                groups={name: {group: dict(passed=sum(r["passed"] for r in rows if r["group"] == group),
                                           total=sum(r["group"] == group for r in rows))
                               for group in ("target", "regression")} for name, rows in records.items()},
                success={name: sum(r["passed"] for r in rows) for name, rows in records.items()},
                count=len(base))
