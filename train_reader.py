"""Practice news reader: is a headline bad, neutral or good for the market?

    %USERPROFILE%\\reader-gpu\\Scripts\\python.exe train_reader.py            train, compare and save
    ... train_reader.py --resume RUN                                      carry on after an interruption

The answers it learns from are scores a bigger local AI (Qwen) gave the headlines in Options-Bot, not human
labels, so this measures how well a small, fast reader copies Qwen. The headlines are from December 2026,
inside the plan's unseen final period: never feed this reader into a model that is tested on 2025 or later.
"""
import argparse
import json
import os
import sqlite3
import statistics
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")  # AMD's fix for training crashes on this card
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no extra code from the internet

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoModelForMaskedLM, AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent
DATABASE = Path.home() / "Options-Bot" / "data" / "market.db"
MODEL, REVISION = "distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"
NAMES = ["bad", "neutral", "good"]
LENGTH, BATCH, PASSES = 96, 16, 8
SEEDS = (1, 2, 3)
SETTINGS = [{"rate": r, "balance": b, "studied": s} for s in (False, True) for r in (2e-5, 5e-5) for b in (False, True)]
CURVE_SIZES, CURVE_SEEDS = (125, 250, 500, 1000), range(10, 20)


def load():
    """Headlines oldest first, without repeats of a story already seen."""
    db = sqlite3.connect(f"file:{DATABASE.as_posix()}?mode=ro", uri=True)
    rows = db.execute("""SELECT h.id, h.title, h.summary, s.direction FROM headlines h
                         JOIN scores s ON s.headline_id = h.id WHERE s.direction IS NOT NULL
                         ORDER BY h.first_seen, h.published, h.id""").fetchall()
    db.close()
    texts = [f"{title}. {summary[:200]}".strip() for _, title, summary, _ in rows]
    grams = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    alike = (grams @ grams.T).tocoo()
    repeats = {int(b) for a, b, v in zip(alike.row, alike.col, alike.data) if a < b and v > 0.7}
    keep = [i for i in range(len(rows)) if i not in repeats]
    return ([rows[i][0] for i in keep], [texts[i] for i in keep],
            np.array([int(np.sign(rows[i][3])) + 1 for i in keep]), len(repeats))


def f1(truth, guess):
    return float(f1_score(truth, guess, average="macro", labels=[0, 1, 2], zero_division=0))


class Bench:
    def __init__(self, run):
        self.run, self.log = run, run / "progress.jsonl"
        self.done = {}
        if self.log.exists():
            for line in self.log.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.done[row["key"]] = row["value"]
        frozen = run / "headline_ids.json"
        ids, texts, labels, repeats = load()
        if frozen.exists():  # new headlines arrive all the time, so a resumed run keeps its first list
            position = {h: i for i, h in enumerate(ids)}
            pick = [position[h] for h in json.loads(frozen.read_text())]
            texts, labels = [texts[i] for i in pick], labels[pick]
        else:
            frozen.write_text(json.dumps(ids))
        a, b = int(len(texts) * .70), int(len(texts) * .85)
        self.parts = {"train": slice(0, a), "check": slice(a, b), "test": slice(b, None)}
        self.texts, self.labels = texts, labels
        self.tokens = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        coded = self.tokens(texts, truncation=True, max_length=LENGTH, padding="max_length", return_tensors="pt")
        self.ids, self.mask = coded["input_ids"].cuda(), coded["attention_mask"].cuda()
        print(f"{len(texts)} headlines after dropping {repeats} repeats: {a} to learn, {b - a} to choose settings, "
              f"{len(texts) - b} for the final test")
        print("  answers:", {n: int((labels == i).sum()) for i, n in enumerate(NAMES)}, flush=True)

    def once(self, key, work):
        """Do a piece of work, or reuse its saved result."""
        if key not in self.done:
            self.done[key] = work()
            with open(self.log, "a", encoding="utf-8") as out:
                out.write(json.dumps({"key": key, "value": self.done[key]}) + "\n")
        return self.done[key]

    def part(self, name):
        return self.texts[self.parts[name]], self.labels[self.parts[name]]

    def guess(self, model, name):
        model.eval()
        ids, mask = self.ids[self.parts[name]], self.mask[self.parts[name]]
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            return torch.cat([model(input_ids=i, attention_mask=m).logits.float().argmax(1)
                              for i, m in zip(ids.split(128), mask.split(128))]).cpu().numpy()

    def study(self, passes=30):
        """Let the language model read the training headlines first, by guessing hidden words."""
        folder = self.run / "studied"
        if (folder / "config.json").exists():
            return folder
        torch.manual_seed(1)
        model = AutoModelForMaskedLM.from_pretrained(MODEL, revision=REVISION).cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
        ids, mask = self.ids[self.parts["train"]], self.mask[self.parts["train"]]
        special = torch.tensor(self.tokens.all_special_ids, device="cuda")
        for _ in range(passes):
            for rows in torch.randperm(len(ids), device="cuda").split(32):
                text = ids[rows].clone()
                hide = (torch.rand(text.shape, device="cuda") < 0.15) & ~torch.isin(text, special)
                target = text.masked_fill(~hide, -100)
                text[hide] = self.tokens.mask_token_id
                with torch.autocast("cuda", torch.bfloat16):
                    loss = model(input_ids=text, attention_mask=mask[rows], labels=target).loss
                step(model, optimizer, loss)
        model.save_pretrained(folder)
        return folder

    def fit(self, setting, seed, passes, size=None, each_pass=None, pool=None, votes=None):
        """votes: each headline's share of bad, neutral and good answers, to learn from instead of one answer."""
        torch.manual_seed(seed)
        source = {"pretrained_model_name_or_path": self.study()} if setting["studied"] else {
            "pretrained_model_name_or_path": MODEL, "revision": REVISION}
        model = AutoModelForSequenceClassification.from_pretrained(
            **source, num_labels=3, id2label=dict(enumerate(NAMES)), label2id={n: i for i, n in enumerate(NAMES)}).cuda()
        pool = np.arange(self.parts["train"].stop) if pool is None else pool
        if size:
            pool = np.random.default_rng(seed).choice(pool, size, replace=False)
        truth = torch.tensor(self.labels if votes is None else votes, device="cuda")
        counts = (np.bincount(self.labels[pool], minlength=3) if votes is None else votes[pool].sum(0)).clip(1)
        weight = torch.tensor(len(pool) / (3 * counts), dtype=torch.float32, device="cuda") if setting["balance"] else None
        optimizer = torch.optim.AdamW(model.parameters(), lr=setting["rate"], weight_decay=0.01)
        pool = torch.tensor(pool, device="cuda")
        total, at = PASSES * -(-len(pool) // BATCH), 0
        for number in range(1, passes + 1):
            model.train()
            for rows in pool[torch.randperm(len(pool), device="cuda")].split(BATCH):
                for group in optimizer.param_groups:
                    group["lr"] = setting["rate"] * min((at + 1) / (0.1 * total), (total - at) / (0.9 * total))
                at += 1
                with torch.autocast("cuda", torch.bfloat16):
                    logits = model(input_ids=self.ids[rows], attention_mask=self.mask[rows]).logits
                step(model, optimizer, torch.nn.functional.cross_entropy(logits.float(), truth[rows], weight))
            if each_pass:
                each_pass(number, model)
        return model


def step(model, optimizer, loss):
    if not torch.isfinite(loss):
        raise SystemExit("FAILED: the loss stopped being a number")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()


def words_reader(bench, balance=("balanced", None)):
    """The simple reader: counts words and phrases, knows no English."""
    (texts, labels), (check, truth) = bench.part("train"), bench.part("check")
    best = None
    for c in (0.3, 1, 3, 10, 30):
        for b in balance:
            model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
                                  LogisticRegression(C=c, class_weight=b, max_iter=3000)).fit(texts, labels)
            score = f1(truth, model.predict(check))
            if best is None or score > best[0]:
                best = score, model
    return best


def frozen_reader(bench):
    """The English model exactly as downloaded, with only a new answer layer on top."""
    body = AutoModel.from_pretrained(MODEL, revision=REVISION).cuda().eval()
    with torch.no_grad():
        x = torch.cat([(body(input_ids=i, attention_mask=m).last_hidden_state * m[..., None]).sum(1) / m.sum(1, True)
                       for i, m in zip(bench.ids.split(128), bench.mask.split(128))]).float().cpu().numpy()
    best = None
    for c in (0.001, 0.01, 0.1, 1):
        for b in ("balanced", None):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight=b, max_iter=3000))
            model.fit(x[bench.parts["train"]], bench.labels[bench.parts["train"]])
            score = f1(bench.part("check")[1], model.predict(x[bench.parts["check"]]))
            if best is None or score > best[0]:
                best = score, model.predict(x[bench.parts["test"]])
    return best


def difference_range(truth, a, b, draws=2000):
    pick = np.random.default_rng(7).integers(0, len(truth), (draws, len(truth)))
    return [float(v) for v in np.percentile([f1(truth[p], a[p]) - f1(truth[p], b[p]) for p in pick], [2.5, 97.5])]


def main(resume):
    began = time.time()
    run = ROOT / "runs" / (resume or datetime.now().strftime("reader-%Y%m%d-%H%M%S"))
    run.mkdir(parents=True, exist_ok=bool(resume))
    print("Run", run.name, "on", torch.cuda.get_device_name())
    bench = Bench(run)
    truth = bench.part("check")[1]

    print("\nTrying settings (score: 1 is perfect, about 0.33 is guessing)")
    results = {}
    for number, setting in enumerate(SETTINGS):
        by_seed = []
        for seed in SEEDS:
            def work():
                scores = []
                bench.fit(setting, seed, PASSES, each_pass=lambda _, m: scores.append(f1(truth, bench.guess(m, "check"))))
                return scores
            by_seed.append(bench.once(f"setting {number} seed {seed}", work))
        middle = [statistics.median(s) for s in zip(*by_seed)]
        results[number] = max((score, -passes) for passes, score in enumerate(middle, 1))
        print(f"  {setting}: best {results[number][0]:.3f} after {-results[number][1]} passes", flush=True)
    chosen = max(results, key=results.get)
    setting, passes = SETTINGS[chosen], -results[chosen][1]
    print(f"Chosen: {setting}, {passes} passes")

    print("\nHow much do more examples help?")
    curve = {}
    for size in (*CURVE_SIZES, None):
        scores = [bench.once(f"curve {size} seed {seed}", lambda: f1(truth, bench.guess(
            bench.fit(setting, seed, passes, size), "check"))) for seed in CURVE_SEEDS]
        curve[size or bench.parts["train"].stop] = [min(scores), statistics.median(scores), max(scores)]
        print(f"  {size or 'all'}: {statistics.median(scores):.3f} ({min(scores):.3f} to {max(scores):.3f})", flush=True)

    print("\nFinal test on the newest headlines")
    texts, truth = bench.part("test")
    words = words_reader(bench)[1].predict(texts)
    frozen = frozen_reader(bench)[1]
    tuned = {}
    for seed in SEEDS:
        model = bench.fit(setting, seed, passes)
        tuned[seed] = bench.guess(model, "test")
        model.save_pretrained(run / f"reader-{seed}")
    bench.tokens.save_pretrained(run / "reader-1")
    order = sorted(SEEDS, key=lambda s: f1(truth, tuned[s]))
    middle = order[len(order) // 2]
    report = {
        "always_neutral": f1(truth, np.ones_like(truth)), "words": f1(truth, words), "frozen": f1(truth, frozen),
        "tuned": {s: f1(truth, g) for s, g in tuned.items()},
        "tuned_minus_words_range": difference_range(truth, tuned[middle], words),
        "agreement": {"always_neutral": float((truth == 1).mean()), "words": float((truth == words).mean()),
                      "frozen": float((truth == frozen).mean()), "tuned": float((truth == tuned[middle]).mean())},
        "detail": classification_report(truth, tuned[middle], target_names=NAMES, output_dict=True, zero_division=0)}
    print(json.dumps({k: v for k, v in report.items() if k != "detail"}, indent=1))
    print(classification_report(truth, tuned[middle], target_names=NAMES, zero_division=0))
    details = {"run": run.name, "model": MODEL, "revision": REVISION, "setting": setting, "passes": passes,
               "labels_from": "qwen3.8:27b prompt 1", "sizes": {k: len(bench.part(k)[1]) for k in bench.parts},
               "curve": curve, "results": report, "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
               "torch": torch.__version__, "minutes": round((time.time() - began) / 60, 1)}
    (run / "run.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    with open(ROOT / "runs" / "register.jsonl", "a", encoding="utf-8") as log:
        log.write(json.dumps(details) + "\n")
    print(f"Finished in {details['minutes']} minutes, peak {details['peak_gb']:.1f} GB")


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--resume", metavar="RUN")
    main(options.parse_args().resume)
