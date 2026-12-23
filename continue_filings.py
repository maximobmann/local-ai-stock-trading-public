"""Extend the three SEC practice checkpoints, keeping the original models and splits."""
from train_filings import (DATA, RUNS, ROOT, SEEDS, LABELS, BATCH, prepare, record, save, evaluate)
import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

PARENT = RUNS / "filings-20261222-161631"
LENGTH = 256
EPOCHS = 2


def low_priority():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        h = ctypes.c_void_p(-1)
        if not k.SetPriorityClass(h, 0x40):
            raise ctypes.WinError()
        if os.cpu_count() == 16 and not k.SetProcessAffinityMask(h, 0xA800):
            raise ctypes.WinError()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_parts():
    cfg = json.loads((PARENT / "config.json").read_text())
    if cfg["data_sha256"] != sha(DATA) or cfg["script_sha256"] != sha(ROOT / "train_filings.py"):
        raise ValueError("The original data or preprocessing changed")
    parts, _ = prepare(map(json.loads, DATA.read_text(encoding="utf8").splitlines()))
    split = {k: [r["id"] for r in v] for k, v in parts.items()}
    if split != json.loads((PARENT / "split.json").read_text()) or cfg["labels"] != LABELS:
        raise ValueError("Split or class mismatch")
    return parts, split, cfg


def main():
    low_priority()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    logging.disable_progress_bar()
    run = RUNS / datetime.now().strftime("filings-extended-%Y%m%d-%H%M%S")
    run.mkdir()
    start = time.monotonic()
    trial = "setup"
    try:
        parts, split, cfg = load_parts()
        cfg.update(parent=PARENT.name, tokens=LENGTH, epochs=EPOCHS, initial_epochs=2,
                   train_blocks=[5, 6], last_block_lr=1e-5, head_lr=1e-4, optimizer="new AdamW",
                   continuation_sha256=sha(Path(__file__)), seeds=SEEDS, batch=BATCH,
                   decision="compare after both passes, keep words unless consistently better on both groups")
        save(run / "config.json", cfg)
        save(run / "split.json", split)
        record(run, "start", **cfg)
        rows = sum(parts.values(), [])
        n = len(parts["train"])
        truth = torch.tensor([LABELS.index(r["kind"]) for r in parts["train"]])
        weights = n / (len(LABELS) * truth.bincount().float())
        tok = AutoTokenizer.from_pretrained(PARENT / "tokenizer", local_files_only=True)
        tok.save_pretrained(run / "tokenizer")
        x = tok([r["text"] for r in rows], return_tensors="pt", truncation=True,
                padding="max_length", max_length=LENGTH)
        mask = x["attention_mask"]
        def direct(model, ix):
            return model(input_ids=x["input_ids"][ix], attention_mask=mask[ix]).logits

        def encode(model):
            # Only the last block and head changed in the original run.
            features = []
            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
                for i in range(0, len(rows), BATCH):
                    ix = slice(i, i+BATCH)
                    outputs = model.distilbert(input_ids=x["input_ids"][ix], attention_mask=mask[ix],
                                               output_hidden_states=True)
                    features.append(outputs.hidden_states[-3].clone())
                    if i % 128 == 0:
                        print("Encoded", min(i+BATCH, len(rows)), "of", len(rows), flush=True)
            return torch.cat(features)

        scores = {}
        for seed in SEEDS:
            trial = f"tuned-{seed}"
            torch.manual_seed(seed + 100)
            record(run, trial+"-start", rng_seed=seed+100, parent_checkpoint=trial)
            model = AutoModelForSequenceClassification.from_pretrained(PARENT / trial, local_files_only=True).eval()
            assert [model.config.id2label[i] for i in range(len(LABELS))] == LABELS
            if seed == SEEDS[0]:
                features = encode(model)
            model.distilbert.requires_grad_(False)
            blocks = model.distilbert.transformer.layer[-2:].requires_grad_(True)
            head = torch.nn.Sequential(model.pre_classifier, torch.nn.ReLU(), model.dropout, model.classifier)
            optimizer = torch.optim.AdamW([dict(params=blocks.parameters(), lr=cfg["last_block_lr"]),
                                           dict(params=head.parameters(), lr=cfg["head_lr"])], weight_decay=.01)

            def cached(ix):
                h = features[ix]
                m = mask[ix, None, None, :].bool()
                for block in blocks:
                    h = block(h, attention_mask=m)
                return head(h[:, 0])

            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
                ix = torch.arange(8)
                torch.testing.assert_close(cached(ix), direct(model, ix), atol=1e-5, rtol=1e-4)
            for epoch in range(1, EPOCHS+1):
                blocks.train()
                head.train()
                losses = []
                for step, ix in enumerate(torch.randperm(n).split(BATCH)):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cpu", torch.bfloat16):
                        logits = cached(ix)
                    loss = torch.nn.functional.cross_entropy(logits.float(), truth[ix], weights)
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    losses.append(loss.item())
                    if step % 10 == 0:
                        print(trial, epoch, step+1, round(float(np.mean(losses)), 4), flush=True)
                record(run, f"{trial}-extra-epoch-{epoch}", loss=float(np.mean(losses)))
            model.eval()
            model.save_pretrained(run / trial)
            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
                valid = torch.arange(n, len(rows))
                pred = torch.cat([cached(ix) for ix in valid.split(BATCH)]).argmax(1)
                reload_model = AutoModelForSequenceClassification.from_pretrained(run / trial, local_files_only=True).eval()
                torch.testing.assert_close(cached(valid[:8]), direct(reload_model, valid[:8]), atol=1e-5, rtol=1e-4)
                del reload_model
            scores[trial] = evaluate(run, trial, np.array(LABELS)[pred.numpy()], parts)
            save(run / "scores.json", scores)
            del model, optimizer, blocks, head
        record(run, "complete", seconds=round(time.monotonic()-start, 2))
    except BaseException as err:
        record(run, trial, failed=repr(err))
        raise


if __name__ == "__main__":
    main()
