"""Can this graphics card train the news reader? Run: %USERPROFILE%\\reader-gpu\\Scripts\\python.exe gpu_test.py

Trains a stand-in with DistilBERT's shape (6 layers, 768 wide, 66 million weights) on made-up text, using the
batch settings in docs/training.md. It starts from random weights, so it tests the hardware, not reading skill.
"""
import argparse
import os
import tempfile
import time

# AMD warns that training on this card can crash without this
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import torch
from torch import nn

WORDS, LENGTH, CLASSES = 30522, 256, 4


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.words, self.places = nn.Embedding(WORDS, 768), nn.Embedding(LENGTH, 768)
        layer = nn.TransformerEncoderLayer(768, 12, 3072, 0.1, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 6, enable_nested_tensor=False)
        self.answer = nn.Linear(768, CLASSES)

    def forward(self, text):
        x = self.words(text) + self.places(torch.arange(text.shape[1], device=text.device))
        return self.answer(self.body(x).mean(1))


def batch(size, random):
    """Text whose class shows in which quarter of the vocabulary 30% of its words come from."""
    label = torch.randint(CLASSES, (size,), generator=random)
    text = torch.randint(WORDS, (size, LENGTH), generator=random)
    quarter = WORDS // CLASSES
    hint = torch.randint(quarter, (size, LENGTH), generator=random) + label[:, None] * quarter
    return torch.where(torch.rand(size, LENGTH, generator=random) < 0.3, hint, text), label


def run(device, seconds, size, accumulate, precise):
    torch.manual_seed(7)
    random = torch.Generator().manual_seed(7)
    model = Reader().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    wait = torch.cuda.synchronize if device == "cuda" else lambda: None
    losses, steps, began = [], 0, None
    while began is None or time.time() - began < seconds:
        total = 0.0
        for _ in range(accumulate):
            text, label = (x.to(device) for x in batch(size, random))
            with torch.autocast(device, torch.bfloat16, enabled=not precise):
                loss = nn.functional.cross_entropy(model(text).float(), label) / accumulate
            loss.backward()
            total += loss.item()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        wait()
        if total != total:
            raise SystemExit("FAILED: the loss became NaN")
        losses.append(total)
        if began is None:
            began = time.time()  # the first step includes one-off setup
        else:
            steps += 1
    speed = steps * size * accumulate / (time.time() - began)

    model.eval()
    text, label = batch(256, torch.Generator().manual_seed(99))
    with torch.no_grad():
        right = torch.cat([model(t.to(device)).argmax(1).cpu() for t in text.split(32)]).eq(label).float().mean()
    print(f"{device}: {steps} updates of {size}x{accumulate}, {speed:.1f} texts a second, "
          f"loss {losses[0]:.3f} -> {sum(losses[-10:]) / len(losses[-10:]):.3f}, new texts right {right:.0%} (guessing 25%)")
    if device == "cuda":
        print(f"  peak graphics memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    return model


def same_after_reload(model, device):
    text, _ = batch(8, torch.Generator().manual_seed(5))
    with tempfile.TemporaryDirectory() as folder:
        torch.save(model.state_dict(), f"{folder}/m.pt")
        copy = Reader().eval()
        copy.load_state_dict(torch.load(f"{folder}/m.pt", map_location="cpu", weights_only=True))
    with torch.no_grad():
        gap = (model(text.to(device)).cpu() - copy(text)).abs().max().item()
    print(f"  saved, reloaded on the processor: largest answer difference {gap:.1e}")
    if gap > 1e-2:
        raise SystemExit("FAILED: the graphics card and processor disagree")


if __name__ == "__main__":
    o = argparse.ArgumentParser()
    o.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    o.add_argument("--seconds", type=float, default=20)
    o.add_argument("--size", type=int, default=4)
    o.add_argument("--accumulate", type=int, default=4)
    o.add_argument("--precise", action="store_true", help="full 32-bit numbers instead of 16-bit")
    a = o.parse_args()
    if a.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("FAILED: PyTorch can't see the graphics card")
        best = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
        torch.cuda.set_device(best)  # skip the small graphics chip built into the processor
        print(torch.__version__, "on", torch.cuda.get_device_name(best))
    same_after_reload(run(a.device, a.seconds, a.size, a.accumulate, a.precise), a.device)
