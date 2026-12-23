"""Fixed local inputs for overnight experiments. No market or model downloads."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
ARCHIVE = RUNS / "guidance-20261222-220040"
PRICES = RUNS / "20261221-221811" / "prices.parquet"
PASSAGES = ARCHIVE / "passages.json"
RARE = ARCHIVE / "rare-sec.json"
EXTRA = RUNS / "guidance-plus-20261222-220418" / "extra.json"
REVIEWS = ROOT / "data" / "confirmed-guidance-v2.json"
LABELS = ["raised", "maintained", "cut", "withdrawn", "absent", "unclear"]
MODEL = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
PINNED = {
    PRICES: "4b413ab9dc6e4b83201c2606b6780540f8f7e9928b1a97cfcb58987c526be229",
    PASSAGES: "ac8f3340027faf7e974d339431e9840ae9cee070d87bb5fa2a302b8ad20c5624",
    RARE: "a42aaa7d1cfd44031d6a857e52635860f860359828b0f69d9171072e689501c0",
    EXTRA: "c08616a2c8388b958bedfdfc581dfd68d7dd013199f34764cd20439cc98faba3",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, value):
    text = value if isinstance(value, str) else json.dumps(value, indent=2, allow_nan=False)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def verify_inputs():
    for path, expected in PINNED.items():
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or changed archived input: {path}")
    return {str(k.relative_to(ROOT)): v for k, v in PINNED.items()}


def apply_review(rows, changes):
    known = {r["id"]: r for r in rows}
    if not isinstance(changes, list):
        raise ValueError("Expected a list of confirmed rows")
    updated = set()
    for change in changes:
        key = change["id"]
        if (key not in known or key in updated or change.get("reviewed") is not True
                or change.get("label") not in LABELS):
            raise ValueError(f"Unknown, duplicate or unconfirmed review: {key}")
        # Never let an import change text, issuer, period, split or feature values.
        known[key].update(label=change["label"], reviewed=True)
        updated.add(key)
    return len(updated)


def guidance(reviews=None):
    data = read(PASSAGES)
    base = data["train"] + data["validation"] + data["new_companies"]
    rare = read(RARE) + read(EXTRA)
    rows = base + rare
    if len({r["id"].replace("-", "") for r in rows}) != len(rows) or len({r["text"] for r in rows}) != len(rows):
        raise ValueError("Duplicate guidance passage or filing")
    count = apply_review(rows, [] if reviews is None else reviews)
    out = {k: [] for k in ("train", "dev", "later", "rare")}
    for r in base:
        year = int(r["filed"][:4])
        if not 2012 <= year <= 2022 or (r["split"] == "train") != (year <= 2020):
            raise ValueError("SEC date boundary changed")
        out["train" if year <= 2020 else "dev" if year == 2021 else "later"].append(r)
    for r in rare:
        year = int("20" + r["id"][-8:-6])
        if not 2012 <= year <= 2022 or (r.get("split") == "train") != (year <= 2020):
            raise ValueError("Rare-event split changed")
        out["train" if year <= 2020 else "rare"].append(r)
    if {r["label"] for r in out["train"]} != set(LABELS):
        raise ValueError("Training must contain all six labels")
    return out, count


def metrics(rows, predictions):
    from sklearn.metrics import precision_recall_fscore_support
    y = [r["label"] for r in rows]
    if len(y) != len(predictions) or not set(predictions).issubset(LABELS):
        raise ValueError("Missing or invalid predictions")
    p, r, f, n = precision_recall_fscore_support(y, predictions, labels=LABELS, average=None, zero_division=0)
    return dict(correct=sum(a == b for a, b in zip(y, predictions)), n=len(y),
                f1=float(f[n > 0].mean()),
                classes={k: dict(precision=float(p[i]), recall=float(r[i]), n=int(n[i]))
                         for i, k in enumerate(LABELS)},
                predictions={row["id"]: str(label) for row, label in zip(rows, predictions)})
