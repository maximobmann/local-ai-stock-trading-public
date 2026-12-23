"""How often does Qwen agree with itself, and do its combined answers train a better reader?

    second_opinions.py score --hours 4    Qwen scores the reader's real headlines again, in newly shuffled groups
    second_opinions.py train              compare learning from one answer with learning from all of them

Run with the reader-gpu Python. The prompt is the one Options-Bot uses. Its database is only read.
Settings are fixed before looking: the ones the first reader chose, two passes, five tries of each kind.
"""
import argparse
import json
import random
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home() / "Options-Bot"))
from optionsbot import news_scorer  # noqa: E402

BASE = ROOT / "runs" / "reader-20261221-223708"
OUT = BASE / "votes"
SCORES = OUT / "scores.jsonl"
QWEN = "qwen3.8:27b"
PASSES, TRIES = 2, (1, 2, 3, 4, 5)


def saved():
    """{round: {headline id: direction}}"""
    rounds = defaultdict(dict)
    if SCORES.exists():
        for line in SCORES.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rounds[row["round"]][row["id"]] = row["direction"]
    return rounds


def score(hours):
    OUT.mkdir(exist_ok=True)
    ids = json.loads((BASE / "headline_ids.json").read_text())
    db = sqlite3.connect(f"file:{(Path.home() / 'Options-Bot/data/market.db').as_posix()}?mode=ro", uri=True)
    rows = {i: {"title": t, "summary": s} for i, t, s in db.execute("SELECT id, title, summary FROM headlines")}
    db.close()
    done, began, end, made, problems, number = saved(), time.time(), time.time() + hours * 3600, 0, 0, 0
    while time.time() < end:
        number += 1
        order = ids[:]
        random.Random(number).shuffle(order)
        for at in range(0, len(order), news_scorer.BATCH):
            group = order[at:at + news_scorer.BATCH]
            if all(i in done[number] for i in group):
                continue
            if time.time() >= end:
                break
            try:
                answers = news_scorer._score(QWEN, [rows[i] for i in group])
                problems = 0
            except (RuntimeError, OSError, ValueError, KeyError, TypeError) as problem:
                problems += 1
                print(f"  skipped a group: {type(problem).__name__}: {str(problem)[:150]}", flush=True)
                if problems >= 10:
                    sys.exit("FAILED: ten groups in a row went wrong")
                time.sleep(5 * problems)
                continue
            with open(SCORES, "a", encoding="utf-8") as out:
                for i, (direction, impact) in zip(group, answers):
                    if direction is not None:
                        out.write(json.dumps({"id": i, "round": number, "direction": direction, "impact": impact}) + "\n")
                        made += 1
            if at % 1000 == 0:
                print(f"  round {number}, {at + len(group)} of {len(order)}, "
                      f"{made / (time.time() - began) * 3600:.0f} an hour", flush=True)
    news_scorer._ollama("/api/generate", {"model": QWEN, "keep_alive": 0})  # give the graphics card back
    print(f"Scored {made} in {(time.time() - began) / 60:.0f} minutes")


def train():
    import numpy as np
    import train_reader as t
    setting = json.loads((BASE / "run.json").read_text(encoding="utf-8"))["setting"]
    bench = t.Bench(BASE)
    ids = json.loads((BASE / "headline_ids.json").read_text())
    rounds = {n: r for n, r in saved().items() if len(r) >= .98 * len(ids)}  # finished rounds only
    if not rounds:
        sys.exit("No finished round yet")
    column = lambda r: np.array([np.sign(r[i]) + 1 if i in r else -1 for i in ids], dtype=int)
    again = {n: column(r) for n, r in rounds.items()}
    votes = np.zeros((len(ids), 3), dtype=np.float32)
    for answers in (bench.labels, *again.values()):
        for i, a in enumerate(answers):
            if a >= 0:
                votes[i, a] += 1
    votes /= votes.sum(1, keepdims=True)
    print(f"{len(rounds)} finished extra rounds. Same answer every time: {(votes.max(1) == 1).mean():.0%} of headlines")

    # The highest score to hope for: Qwen's own second opinion, marked against its first.
    for name in ("check", "test"):
        part, truth = bench.parts[name], bench.part(name)[1]
        pairs = [(t.f1(truth, a[part]), (truth == a[part]).mean()) for a in again.values()]
        print(f"  {name}: Qwen against its own first answer {np.mean([p[0] for p in pairs]):.3f}, "
              f"same answer {np.mean([p[1] for p in pairs]):.0%}", flush=True)

    guesses = {}
    for kind, target in (("one answer", None), ("all answers", votes)):
        for seed in TRIES:
            def work():
                model = bench.fit(setting, seed, PASSES, votes=target)
                model.save_pretrained(OUT / f"{kind.replace(' ', '-')}-{seed}")
                return {n: bench.guess(model, n).tolist() for n in ("check", "test")}
            guesses[kind, seed] = bench.once(f"votes {len(rounds)} rounds, {kind}, seed {seed}", work)

    draw, summary = np.random.default_rng(1), {"run": "second-opinions", "rounds": len(rounds)}
    for name in ("check", "test"):
        part = bench.parts[name]
        for goal, truth in (("Qwen's first answer", bench.labels[part]), ("Qwen's most common answer", votes[part].argmax(1))):
            table = {k: [np.array(guesses[k, s][name]) for s in TRIES] for k in ("one answer", "all answers")}
            middle = {k: float(np.mean([t.f1(truth, g) for g in v])) for k, v in table.items()}
            gaps = []
            for _ in range(1000):
                pick = draw.integers(0, len(truth), len(truth))
                a, b = (np.mean([t.f1(truth[pick], g[pick]) for g in table[k]]) for k in ("one answer", "all answers"))
                gaps.append(b - a)
            low, high = np.percentile(gaps, [2.5, 97.5])
            same = {k: float(np.mean([(g == truth).mean() for g in v])) for k, v in table.items()}
            summary[f"{name}, {goal}"] = {"score": middle, "same": same, "gap_range": [float(low), float(high)]}
            print(f"  {name}, against {goal}: one answer {middle['one answer']:.3f} ({same['one answer']:.0%}), all answers "
                  f"{middle['all answers']:.3f} ({same['all answers']:.0%}), difference {low:+.3f} to {high:+.3f}", flush=True)
    (OUT / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(ROOT / "runs" / "register.jsonl", "a", encoding="utf-8") as log:
        log.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    o = argparse.ArgumentParser()
    o.add_argument("job", choices=["score", "train"])
    o.add_argument("--hours", type=float, default=4)
    a = o.parse_args()
    score(a.hours) if a.job == "score" else train()
