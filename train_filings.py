"""Local SEC event-type practice. No price data, network access or final test."""
import ctypes
import hashlib
import json
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "3"
os.environ.update(TORCH_BLAS_PREFER_HIPBLASLT="0", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO",
                  TOKENIZERS_PARALLELISM="false", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
if __name__ == "__main__" and os.name == "nt":
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    handle = kernel.GetCurrentProcess()
    kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    if os.cpu_count() == 16 and not kernel.SetProcessAffinityMask(handle, 0xA800):
        raise ctypes.WinError()
    if not kernel.SetPriorityClass(handle, 0x40):  # idle
        raise ctypes.WinError()

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from collect_filings import COMPANIES, KINDS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "filings.jsonl"
RUNS = ROOT / "runs"
UNSEEN = COMPANIES[::5]
LABELS = sorted(KINDS)
LENGTH, BATCH, SEEDS = 128, 16, [1, 2, 3]
MODEL, REVISION = "distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"

HEADER = re.compile(
    r"(?ix)\b(?:items?\s*\d+\s*\.\s*\d{2}(?:\s*\([a-z]\))?|"
    r"(?:1\s*\.\s*01|2\s*\.\s*0[23]|5\s*\.\s*0[27]|[789]\s*\.\s*01)|"
    r"results\s+of\s+operations\s+(?:and|&)\s+financial\s+condition|regulation\s+(?:f\.?\s*d\.?|fair)\s+disclosures?|"
    r"entry\s+into\s+a\s+material\s+contract|compensatory\s+arrangements\s+of\s+chairman,\s+president\s+and\s+chief\s+executive\s+officer|other\s+events|(?:entry\s+into\s+a\s+)?material\s+definitive\s+agreement|"
    r"submission\s+of\s+matters\s+to\s+a\s+vote\s+of\s+(?:security|share|stock)\s*holders|"
    r"(?:departure|election|appointment)\s+of\s+directors?(?:\s+or\s+certain\s+officers)?|"
    r"(?:appointment|compensatory\s+arrangements)\s+of\s+certain\s+officers|"
    r"(?:creation\s+of\s+a\s+)?direct\s+financial\s+obligation|"
    r"financial\s+statements\s+and\s+exhibits)\b")
REFERENCE = re.compile(r"(?i)^the information set forth in .*?incorporated .*?by reference.{0,100}$")


def clean(text):
    text = " ".join(text.replace("\ufffd", " ").split())
    if REFERENCE.match(text) and len(text) < 210:
        return ""
    text = HEADER.sub(" ", text)
    text = re.sub(r"(?i)^\s*creation of revolving credit facilities\b", " ", text)
    text = re.sub(r"(?i)^(?:[\W_]*\([a-f]\))+", " ", text)
    return " ".join(text.split()).strip(" .,:;-–—()")


def fingerprint(text):
    # Compare template language without dates, dollar amounts or punctuation.
    words = re.findall("[a-z]+", text.lower())[:128]
    return set(zip(words, words[1:], words[2:]))


def prepare(rows):
    parts = {"train": [], "validation": [], "new_companies": []}
    counts, prior = Counter(), []
    for row in sorted(rows, key=lambda r: (r["filed"], r["id"])):
        if not "2012" <= row["filed"] < "2023":
            counts["reserved"] += 1
            continue
        unseen = row["company"] in UNSEEN
        if row["filed"] < "2021" and unseen:
            counts["excluded_company"] += 1
            continue
        text = clean(row["text"])
        grams = fingerprint(text)
        if len(grams) < 6:
            counts["unusable"] += 1
            continue
        if any(len(grams & other) >= .85 * max(len(grams), len(other)) for other in prior):
            counts["repeats"] += 1
            continue
        prior.append(grams)
        part = "train" if row["filed"] < "2021" else ("new_companies" if unseen else "validation")
        parts[part].append({**row, "text": text})
    return parts, counts


def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf8")


def record(run, trial, **fields):
    row = dict(run=run.name, time=datetime.now().isoformat(timespec="seconds"), trial=trial, **fields)
    with (RUNS / "register.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(row), file=f)
    print(row, flush=True)


def evaluate(run, name, pred, parts):
    report = {}
    start = 0
    for part in ("validation", "new_companies"):
        rows = parts[part]
        truth = [r["kind"] for r in rows]
        guesses = pred[start:start+len(rows)]
        start += len(rows)
        report[part] = classification_report(truth, guesses, labels=LABELS, output_dict=True, zero_division=0)
        report[part]["matrix"] = confusion_matrix(truth, guesses, labels=LABELS).tolist()
        report[part]["predictions"] = dict(zip([r["id"] for r in rows], guesses))
    save(run / (name + ".json"), report)
    scores = {k: v["macro avg"]["f1-score"] for k, v in report.items()}
    record(run, name, macro_f1=scores)
    return scores


def linear(run, name, x, y, parts):
    pre = (TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
           if name == "words" else StandardScaler())
    clf = make_pipeline(pre, LogisticRegression(alpha=1/3 if name == "words" else 100,
                                                 class_weight="balanced", max_iter=2000))
    clf.fit(x[:len(y)], y)
    path = run / (name + ".joblib")
    joblib.dump(clf, path)
    pred = clf.predict(x[len(y):])
    np.testing.assert_array_equal(pred, joblib.load(path).predict(x[len(y):]))
    return evaluate(run, name, pred, parts)


def encode(run, texts):
    import torch
    from transformers import AutoModel, AutoTokenizer, logging

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    logging.disable_progress_bar()
    logging.set_verbosity_error()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    tokenizer.save_pretrained(run / "tokenizer")
    tokens = tokenizer(texts, max_length=LENGTH, truncation=True, padding="max_length", return_tensors="pt")
    base = AutoModel.from_pretrained(MODEL, revision=REVISION, local_files_only=True).eval()
    features, pooled = [], []
    mask = tokens["attention_mask"]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for i in range(0, len(texts), BATCH):
            m = mask[i:i+BATCH]
            out = base(input_ids=tokens["input_ids"][i:i+BATCH], attention_mask=m, output_hidden_states=True)
            features.append(out.hidden_states[-2].clone())
            pooled.append((out.last_hidden_state * m[..., None]).sum(1) / m.sum(1, True))
            if i % 128 == 0:
                print(datetime.now().strftime("%H:%M:%S"), "Encoded", i+len(m), "/", len(texts), flush=True)
    return torch.cat(features), mask, torch.cat(pooled).float().numpy(), tokens


def main():
    run = RUNS / datetime.now().strftime("filings-%Y%m%d-%H%M%S")
    run.mkdir(parents=True)
    start = time.monotonic()
    trial = "prepare"
    try:
        parts, skipped = prepare(map(json.loads, DATA.read_text(encoding="utf8").splitlines()))
        rows = sum(parts.values(), [])
        texts = [r["text"] for r in rows]
        y = [r["kind"] for r in parts["train"]]
        config = dict(model=MODEL, revision=REVISION, device="cpu", autocast="bf16", threads=3, attention_dropout=0., tokens=LENGTH, batch=BATCH,
                      seeds=SEEDS, epochs=2, last_block_lr=2e-5, head_lr=3e-4, unseen=UNSEEN, labels=LABELS,
                      data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      skipped=skipped, sizes={k: len(v) for k, v in parts.items()})
        save(run / "config.json", config)
        save(run / "split.json", {k: [r["id"] for r in v] for k, v in parts.items()})
        record(run, "start", **config)
        trial = "words"
        scores = {"words": linear(run, trial, texts, y, parts)}
        trial = "encode"
        features, mask, pooled, tokens = encode(run, texts)
        trial = "frozen"
        scores[trial] = linear(run, trial, pooled, y, parts)
        for seed in SEEDS:
            trial = f"tuned-{seed}"
            scores[trial] = tune(run, seed, features, mask, tokens, y, parts)
        save(run / "scores.json", scores)
        record(run, "complete", seconds=round(time.monotonic()-start, 2))
    except BaseException as err:
        record(run, trial, failed=repr(err))
        raise


def tune(run, seed, features, mask, tokens, y, parts):
    """Cache the first five layers once. Save ordinary, portable DistilBERT weights."""
    import torch
    from transformers import AutoModelForSequenceClassification

    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, attention_dropout=0., num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={n: i for i, n in enumerate(LABELS)})
    model.distilbert.requires_grad_(False)
    block = model.distilbert.transformer.layer[-1].requires_grad_(True)
    head = torch.nn.Sequential(model.pre_classifier, torch.nn.ReLU(), model.dropout, model.classifier)
    optimizer = torch.optim.AdamW([dict(params=block.parameters(), lr=2e-5),
                                   dict(params=head.parameters(), lr=3e-4)], weight_decay=.01)
    truth = torch.tensor([LABELS.index(n) for n in y])
    weight = len(y) / (len(LABELS) * truth.bincount().float())
    valid = torch.arange(len(y), len(features))

    def predict(ix):
        m = mask[ix, None, None, :].bool()
        return head(block(features[ix], attention_mask=m)[:, 0])

    def check_cache(loaded):
        ix = valid[:8]
        direct = loaded(input_ids=tokens["input_ids"][ix], attention_mask=mask[ix]).logits
        torch.testing.assert_close(predict(ix), direct, atol=1e-5, rtol=1e-4)

    model.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        check_cache(model)
    for epoch in (1, 2):
        block.train()
        head.train()
        losses = []
        for step, ix in enumerate(torch.randperm(len(y)).split(BATCH)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = predict(ix)
            loss = torch.nn.functional.cross_entropy(logits.float(), truth[ix], weight)
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            if step % 10 == 0:
                print(datetime.now().strftime("%H:%M:%S"), "seed", seed, "epoch", epoch, "step", step+1,
                      "mean loss", round(np.mean(losses), 4), flush=True)
        record(run, f"tuned-{seed}-epoch-{epoch}", loss=float(np.mean(losses)))
    model.eval()
    folder = run / f"tuned-{seed}"
    model.save_pretrained(folder)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        check_cache(AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).eval())
        pred = torch.cat([predict(ix) for ix in valid.split(BATCH)]).argmax(1)
    return evaluate(run, folder.name, np.array(LABELS)[pred.numpy()], parts)


if __name__ == "__main__":
    main()
