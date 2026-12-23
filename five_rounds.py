"""Run five successive SEC reader rounds locally. Reuse four frozen blocks and check all saved predictions."""
from continue_filings import load_parts, low_priority, sha, LENGTH, EPOCHS
import argparse
from train_filings import (DATA, RUNS, ROOT, SEEDS, LABELS, BATCH, prepare, record, save, evaluate)
import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np


PARENT = RUNS / "filings-extended-20261222-170146"
RATES = (8e-6, 6e-6, 4e-6, 2e-6, 1e-6)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, help="Existing filings-five-... folder name in runs")
    args = parser.parse_args()
    low_priority()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    logging.disable_progress_bar()
    if args.resume:
        if Path(args.resume).name != args.resume or not args.resume.startswith("filings-five-"):
            raise ValueError("Use the run name, not a path")
        run = RUNS / args.resume
    else:
        run = RUNS / datetime.now().strftime("filings-five-%Y%m%d-%H%M%S")
        run.mkdir()
    start = time.monotonic()
    trial = "setup"
    try:
        parts, split, _ = load_parts()
        cfg = read(PARENT / "config.json")
        if read(PARENT / "split.json") != split or cfg["tokens"] != LENGTH:
            raise ValueError("Different split or length")
        cfg.update(parent=PARENT.name, initial_epochs=4, epochs=EPOCHS, rounds=len(RATES),
                   last_block_lr=list(RATES), head_lr=[10*r for r in RATES],
                   optimizer="fresh AdamW per checkpoint each round", weight_decay=.01,
                   five_sha256=sha(Path(__file__)), validation="fixed, after each round",
                   decision="Finish all five rounds. Compare median macro F1 for each group against words.")
        if args.resume:
            if cfg != read(run/"config.json") or split != read(run/"split.json"):
                raise ValueError("Cannot resume with different settings")
            record(run, "resume")
        else:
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
            # The first four blocks were frozen for every parent model.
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


        valid = torch.arange(n, len(rows))
        features = None
        all_scores = {}
        for number, rate in enumerate(RATES, 1):
            dest = run / f"round-{number}"
            dest.mkdir(exist_ok=True)
            prev = PARENT if number == 1 else run / f"round-{number-1}"
            scores = {}
            for seed in SEEDS:
                name = f"tuned-{seed}"
                trial = f"round-{number}/{name}"
                checkpoint = dest / name
                verified = dest / f"{name}-verified.json"
                if args.resume and verified.exists():
                    if sha(checkpoint/"model.safetensors") != read(verified)["sha256"]:
                        raise ValueError("Checkpoint changed since verification")
                    report = read(dest / f"{name}.json")
                    scores[name] = {k: v["macro avg"]["f1-score"] for k,v in report.items()}
                    continue
                rng_seed = 100*(number+1)+seed
                torch.manual_seed(rng_seed)
                record(run, trial+"-start", rng_seed=rng_seed, block_lr=rate, head_lr=rate*10,
                       parent_checkpoint=str((prev/name).relative_to(RUNS)))
                model = AutoModelForSequenceClassification.from_pretrained(prev / name, local_files_only=True).eval()
                assert [model.config.id2label[i] for i in range(len(LABELS))] == LABELS
                if features is None:
                    features = encode(model)
                model.distilbert.requires_grad_(False)
                blocks = model.distilbert.transformer.layer[-2:].requires_grad_(True)
                head = torch.nn.Sequential(model.pre_classifier, torch.nn.ReLU(), model.dropout, model.classifier)
                optimizer = torch.optim.AdamW([dict(params=blocks.parameters(), lr=rate),
                                               dict(params=head.parameters(), lr=10*rate)], weight_decay=.01)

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
                        if step % 20 == 0:
                            print(trial, epoch, step+1, round(float(np.mean(losses)), 4), flush=True)
                    record(run, f"{trial}-extra-epoch-{epoch}", loss=float(np.mean(losses)))
                model.eval()
                model.save_pretrained(checkpoint)
                with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
                    pred = torch.cat([cached(ix) for ix in valid.split(BATCH)]).argmax(1)
                    # Verify every saved tensor. Reuse cached activations for the unchanged lower layers.
                    loaded = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).eval()
                    state = loaded.state_dict()
                    for key, value in model.state_dict().items():
                        if not torch.equal(value, state[key]):
                            raise ValueError("Checkpoint reload mismatch " + key)
                    del state
                    torch.testing.assert_close(cached(valid[:8]), direct(loaded, valid[:8]), atol=1e-5, rtol=1e-4)
                    blocks = loaded.distilbert.transformer.layer[-2:]
                    head = torch.nn.Sequential(loaded.pre_classifier, torch.nn.ReLU(), loaded.dropout, loaded.classifier).eval()
                    replay = torch.cat([cached(ix) for ix in valid.split(BATCH)]).argmax(1)
                    if not torch.equal(pred, replay):
                        raise ValueError("Validation predictions changed on reload")
                scores[name] = evaluate(dest, name, np.array(LABELS)[replay.numpy()], parts)
                info = dict(sha256=sha(checkpoint/"model.safetensors"), reproduced=len(valid),
                            correct=sum(LABELS[p]==r["kind"] for p,r in zip(replay.tolist(),rows[n:],strict=True)))
                save(verified, info)
                record(run, trial+"-verified", **info, macro_f1=scores[name])
                del loaded, model, optimizer, blocks, head
            save(dest / "scores.json", scores)
            all_scores[dest.name] = scores
            save(run / "scores.json", all_scores)
            record(run, dest.name+"-complete", elapsed=round(time.monotonic()-start,1))
        record(run, "complete", seconds=round(time.monotonic()-start,2))
    except BaseException as err:
        record(run, trial, failed=repr(err))
        raise


if __name__ == "__main__":
    main()
