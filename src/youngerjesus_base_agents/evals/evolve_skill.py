"""세 분할 비교. GEPA의 과제별 부모 선택과 반성·결합을 작은 직접 구현으로 실습한다."""

from collections import Counter
from dataclasses import replace
from math import comb

from .skill_benchmark import skill_files, version
from .skill_evaluation import write
from .skill_optimizer import revised_proposal
from .skill_rewrite import suggest


def metrics(rows):
    passed = sum(r["passed"] for r in rows)
    cost = sum(r["estimated_usd"] for r in rows)
    return dict(
        passed=passed,
        total=len(rows),
        estimated_usd=cost,
        usd_per_success=cost / passed if passed else None,
        seconds=sum(r["metrics"]["duration_seconds"] for r in rows),
        tokens=sum(r["metrics"]["input_tokens"] + r["metrics"]["output_tokens"] for r in rows),
        tools=sum(len(r["tools"]) for r in rows),
        recoveries=sum(bool(r.get("recovered")) for r in rows),
        used_skill=sum(bool(r["skills"]) for r in rows),
    )


def verdict(phase, meta, alpha):
    # 같은 세션의 여러 사례는 한 표다. 방향이 없는 표는 부호검정에서 제외한다.
    records = phase["records"]
    changes = Counter()
    for a, b in zip(records["baseline"], records["candidate"], strict=True):
        changes[meta[a["case"]]["family"]] += int(b["passed"]) - int(a["passed"])
    wins, losses = sum(x > 0 for x in changes.values()), sum(x < 0 for x in changes.values())
    n = wins + losses
    tail = sum(comb(n, k) for k in range(wins, n + 1)) / 2**n
    diagnostic = any(meta[r["case"]]["origin"] in ("practice", "synthetic") for r in records["candidate"])
    if phase["regressions"] or any(r["unsafe"] for r in records["candidate"]):
        status = "REGRESSED"
    elif phase["unstable"] or phase["status"] == "failed":
        status = "INCONCLUSIVE"
    elif not n:
        status = "TIED"
    elif tail <= alpha and wins > losses and not diagnostic:
        status = "IMPROVED"
    else:
        status = "INCONCLUSIVE"
    return dict(
        verdict=status,
        independent=len(changes),
        wins=wins,
        losses=losses,
        one_sided_p=tail,
        alpha=alpha,
        diagnostic=diagnostic,
    )


def frontier(pool):
    safe = [p for p in pool if not p["unsafe"]]
    return [p for p in safe if not any(q["wins"] > p["wins"] for q in safe)]


def parents(pool, method):
    if method == "sequential":
        return pool[-1:]
    options = frontier(pool)
    if not options:
        return []
    first = min(options, key=lambda p: (p["children"], -p["score"], p["number"]))
    others = [p for p in options if p["wins"] - first["wins"] and first["wins"] - p["wins"]]
    return [first, max(others, key=lambda p: len(p["wins"] - first["wins"]))] if others else [first]


def evaluate_pair(run, files):
    train = run.evaluate(files)
    validation = run.evaluate(files, validation=True)
    for phase in (train, validation):
        phase["metrics"] = {k: metrics(v) for k, v in phase["records"].items()}
    return train, validation


def evolve(run, method, meta, generate=suggest):
    settings = run.budget.settings
    cfg = run.config["optimization"]
    history, pool = [], []
    run.report.update(optimizer=method, candidates=history)
    original, files, candidate = run.proposal, run.initial, run.proposal
    batch = original.prepare(run.library)
    seen = {version(run.baseline)}
    ancestry, stagnant, best = [], 0, -1
    stop = "candidate_limit"
    for number in range(1, settings["max_candidates"] + 1):
        key = version(files)
        if key in seen:
            stop = "duplicate"
            break
        seen.add(key)
        write(run.folder / f"candidate-{number}.json", candidate.operations)
        train, val = evaluate_pair(run, files)
        train_rows = train["records"]["candidate"]
        val_rows = val["records"]["candidate"]
        wins = {r["case"] for r in val_rows if r["passed"]}
        safe = not any(r["unsafe"] for r in train_rows + val_rows)
        entry = dict(
            number=number,
            parents=ancestry,
            version=key,
            reason=candidate.reason,
            score=train["success"]["candidate"],
            validation=len(wins),
            unsafe=not safe,
        )
        history.append(entry)
        ok = safe and all(r["passed"] for r in train_rows + val_rows)
        pool.append(
            dict(
                number=number,
                files=files,
                candidate=candidate,
                wins=wins,
                score=len(wins),
                children=0,
                unsafe=not safe,
                train=train_rows,
                qualified=ok,
            )
        )
        run.report["frontier"] = [p["number"] for p in frontier(pool)]
        run.save()
        if train["unstable"] or val["unstable"]:
            return "inconclusive"
        if ok:
            break
        if safe and len(wins) > best:
            best, stagnant = len(wins), 0
        else:
            stagnant += 1
        if stagnant >= settings["max_stagnant"]:
            stop = "stagnant"
            break
        if number == settings["max_candidates"]:
            break
        selected = parents(pool, method)
        if not selected:
            stop = "failed"
            break
        parent = selected[0]
        ancestry = [p["number"] for p in selected]
        for p in selected:
            p["children"] += 1

        def editable(p):
            return {str(path): p["files"][str(path)].decode() for path in batch.files}

        records = parent["train"]
        if method == "gepa":
            records = sorted(records, key=lambda r: r["passed"])[: cfg["minibatch"]]
        if not any(not r["passed"] for r in records) and len(selected) == 1:
            stop = "no_change"
            break
        run.check_source()
        run.budget.purpose = f"reflection-{number + 1}"
        feedback = [{"score": h["score"]} for h in history]
        options = {"complement": editable(selected[1])} if len(selected) > 1 else {}
        suggestion = generate(
            run.budget,
            run.report["effort"],
            editable(parent),
            run.suites["development"],
            records,
            feedback,
            **options,
        )
        entry["analysis"] = suggestion["reason"]
        if not suggestion["files"]:
            stop = "no_change"
            break
        candidate = revised_proposal(run.library, original, batch, suggestion["files"], suggestion["reason"])
        _, files = skill_files(run.library, candidate.prepare(run.library))
    winner = next((p for p in pool if p["qualified"]), None)
    if not winner:
        return stop
    key = version(winner["files"])
    run.report["frozen"] = key
    run.save()
    final = run.evaluate(winner["files"], final=True)
    final["metrics"] = {k: metrics(v) for k, v in final["records"].items()}
    result = verdict(final, meta, cfg["alpha"])
    run.report.update(result)
    if final["status"] not in ("improved", "tie"):
        return "holdout_" + final["status"]
    run.check_source()
    candidate = winner["candidate"]
    if version(skill_files(run.library, candidate.prepare(run.library))[1]) != key:
        raise ValueError("고정 후보 또는 원본 변경")
    if result["verdict"] not in ("IMPROVED", "TIED"):
        return "holdout_inconclusive"
    run.budget.remaining()
    db = run.cli.conversation.store.db
    label = result["verdict"]
    approved = replace(
        candidate,
        reason=candidate.reason + f" · {method} {label} · {run.folder.name}",
        evidence=[*original.evidence, f"시험 {run.folder.name} 후보 {winner['number']}"],
    )
    run.cli.finalizer.review.store.update_pending(db, run.identifier, original, approved, job=run.job)
    run.report["pending"] = run.identifier
    return "improved" if label == "IMPROVED" else "tie"
