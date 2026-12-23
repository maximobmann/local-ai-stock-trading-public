"""Offline DistilBERT worker in the reader-gpu environment, isolated from CPU-only modules."""
from pathlib import Path
import json
import os
import time

from night_data import MODEL, REVISION, LABELS, atomic, guidance, metrics


def gpu_conflict():
    """Briefly probe the existing collector lock. Never stop, unload or reconfigure another app."""
    lock = Path.home() / "Options-Bot" / "data" / "collector.lock"
    if os.name == "nt" and lock.exists():
        import msvcrt
        try:
            with lock.open("rb", buffering=0) as f:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBRLCK, 1)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            return "Options-Bot collector lock held or inaccessible"
    if os.name == "nt":
        import subprocess
        try:
            listing = subprocess.check_output(["tasklist.exe", "/fo", "csv", "/nh"],
                                               timeout=6, creationflags=subprocess.CREATE_NO_WINDOW)
            if b"rocketleague.exe" in listing.lower():
                return "Rocket League is running"
        except (OSError, subprocess.SubprocessError):
            return "Could not check active games"
    import http.client
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=2)
    try:
        connection.request("GET", "/api/ps")
        response = connection.getresponse()
        if response.status != 200 or json.loads(response.read())["models"]:
            return "Ollama is busy or status is unavailable"
    except ConnectionRefusedError:
        pass  # Ollama is not listening.
    except (OSError, ValueError, KeyError, http.client.HTTPException):
        return "Could not check local Ollama status"
    finally:
        connection.close()
    return None


def reader_job(dest, reviews, seed, device, epochs, patience):
    os.environ.update(TORCH_BLAS_PREFER_HIPBLASLT="0", HF_HUB_OFFLINE="1",
                      USE_HUB_KERNELS="NO", TOKENIZERS_PARALLELISM="false")
    if device == "cpu":
        os.environ.update(HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, logging
    logging.disable_progress_bar()
    logging.set_verbosity_error()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    hardware = "CPU"
    last_check = 0.

    def guard():
        nonlocal last_check
        if device == "cuda" and time.monotonic() - last_check > 10:
            busy = gpu_conflict()
            if busy:
                raise RuntimeError(busy)
            last_check = time.monotonic()

    guard()
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.version.hip:
            raise RuntimeError("ROCm device not available")
        hardware = torch.cuda.get_device_name(0)
        if "9070" not in hardware or torch.cuda.mem_get_info()[0] < 6 * 2**30:
            raise RuntimeError("Expected a free RX 9070 XT with at least 6 GiB available")
    print("reader device", hardware, flush=True)
    groups, reviewed = guidance(reviews)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, num_labels=len(LABELS),
        attention_dropout=0., id2label=dict(enumerate(LABELS)),
        label2id={k: i for i, k in enumerate(LABELS)}).to(device)
    model.distilbert.requires_grad_(False)
    trainable = model.distilbert.transformer.layer[-2:].requires_grad_(True)
    head = list(model.pre_classifier.parameters()) + list(model.classifier.parameters())
    opt = torch.optim.AdamW([{"params": trainable.parameters(), "lr": 2e-5},
                             {"params": head, "lr": 3e-4}], weight_decay=.01)
    y = torch.tensor([LABELS.index(r["label"]) for r in groups["train"]], device=device)
    weight = len(y) / (len(LABELS) * y.bincount().float())

    def tokenize(tokenizer, key):
        return tokenizer([r["text"] for r in groups[key]], truncation=True, max_length=112,
                         padding="max_length", return_tensors="pt").to(device)

    def logits(net, data, ix):
        guard()
        with torch.autocast(device, dtype=torch.bfloat16):
            return net(input_ids=data.input_ids[ix], attention_mask=data.attention_mask[ix]).logits.float()

    @torch.no_grad()
    def evaluate(net, data, key):
        net.eval()
        guesses = torch.cat([logits(net, data, slice(i, i+16)) for i in range(0,len(groups[key]),16)])
        if not torch.isfinite(guesses).all():
            raise ValueError("Non-finite validation logits")
        return metrics(groups[key], [LABELS[i] for i in guesses.argmax(1).tolist()])

    train, dev = tokenize(tok, "train"), tokenize(tok, "dev")
    curve = []
    best = None
    best_epoch = 0
    for epoch in range(1, epochs+1):
        model.train()
        model.distilbert.embeddings.eval()
        for layer in model.distilbert.transformer.layer[:-2]:
            layer.eval()
        losses = []
        for ix in torch.randperm(len(y), device=device).split(16):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(logits(model, train, ix), y[ix], weight)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.item()))
        val = evaluate(model, dev, "dev")
        curve.append(dict(epoch=epoch, loss=sum(losses)/len(losses), dev_f1=val["f1"]))
        print(curve[-1], flush=True)
        if best is None or val["f1"] > best["f1"] + .002:
            best, best_epoch = val, epoch
            model.save_pretrained(dest/"model")
            tok.save_pretrained(dest/"model")
        atomic(dest/"curve.json", curve)
        if epoch - best_epoch >= patience:
            break
    del opt, trainable, head, model
    restored = AutoModelForSequenceClassification.from_pretrained(dest/"model", local_files_only=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained(dest/"model", local_files_only=True)
    scores = {k: evaluate(restored, tokenize(tokenizer,k), k) for k in ("dev", "later", "rare")}
    if best["predictions"] != scores["dev"]["predictions"]:
        raise RuntimeError("Best checkpoint changed on reload")
    return dict(seed=seed, model=MODEL, revision=REVISION, hardware=hardware, device=device,
                best_epoch=best_epoch, curve=curve, scores=scores, reviewed=reviewed,
                verified=True, early_stop=len(curve)<epochs)

