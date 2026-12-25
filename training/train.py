"""
Train the network with simulated spectra, made on the GPU while it learns: no spectrum is seen twice.

    python training/train.py --name medium --hours 3

It writes training/runs/<name>/: checkpoint.pt every few minutes, log.jsonl and, at the end, network.npz for the app.
With --teacher another.npz, it learns the probabilities of a larger network, already trained, besides the right answers.
With --start, it goes on learning from a trained one, for example after a change in the simulator.
If it stops for any reason, the same command goes on from the last checkpoint; it also restarts by itself after an
error of the GPU, goes back to the last checkpoint if the weights are damaged, and takes fewer spectra in each step if
they do not fit in the memory of the GPU.
"""
import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from network import Features, GammaNetwork  # noqa: E402
from simulator import LABELS, Simulator  # noqa: E402

SIZES = {
    "small": dict(widths=(48, 96, 160), blocks=(1, 1, 0), layers=3, heads=8, growth=2),
    "medium": dict(widths=(96, 176, 320), blocks=(2, 2, 0), layers=6, heads=8, growth=3),   # the one of the app
    "large": dict(widths=(96, 192, 384), blocks=(3, 3, 1), layers=8, heads=12, growth=4, dropout=0.05),
}
SHARE_WEIGHT = 0.3        # of the second output, the share of the counts that each class gives
TEACHER_WEIGHT = 0.8      # of the probabilities of the teacher; the rest, of the right answers
NO_MEMORY = 3             # exit code of the worker when the spectra of a step do not fit in the GPU


def losses(logits, shares, labels, share):
    presence = F.binary_cross_entropy_with_logits(logits, labels, reduction="none").sum(1)
    return presence, F.binary_cross_entropy_with_logits(shares, share, reduction="none").sum(1)


class Validation:
    """Spectra with other scenes, always the same ones."""

    def __init__(self, device, features, count, batch, scenes):
        simulator = Simulator(device, 987654, scenes=scenes, backgrounds=4 * scenes)
        self.parts = []
        for _ in range(max(1, count // batch)):
            simulator.refresh(scenes=scenes)
            b = simulator.batch(batch)
            channels, scalars = features(b.energies, b.counts, b.background, b.factor)
            self.parts.append((channels.half(), scalars, b.labels, b.share, b.factor > 0))

    @torch.no_grad()
    def __call__(self, model, autocast):
        model.eval()
        logits, labels, known = [], [], []
        for channels, scalars, label, _, has in self.parts:
            with autocast():
                out, _ = model(channels.float(), scalars)
            logits.append(out.float())
            labels.append(label)
            known.append(has)
        logits, labels, known = torch.cat(logits), torch.cat(labels), torch.cat(known)
        result = {"loss": F.binary_cross_entropy_with_logits(logits, labels, reduction="none").sum(1).mean().item()}
        for name, rows in (("with_bg", known), ("without_bg", ~known)):
            x, y = logits[rows], labels[rows]
            seen = x > 0
            hit = (seen & (y > 0)).sum(0).float()
            f1 = 2 * hit / (seen.sum(0) + y.sum(0)).clamp(min=1)
            order = x.argsort(0, descending=True)
            sorted_y = y.gather(0, order)
            precision = sorted_y.cumsum(0) / torch.arange(1, len(y) + 1, device=y.device)[:, None]
            empty = y.sum(1) == 0
            result[name] = {
                "loss": F.binary_cross_entropy_with_logits(x, y, reduction="none").sum(1).mean().item(),
                "f1": f1.mean().item(),
                "average_precision": ((precision * sorted_y).sum(0) / y.sum(0).clamp(min=1)).mean().item(),
                "false_alarms": seen[empty].any(1).float().mean().item(),
            }
        result["f1_by_class"] = dict(zip(LABELS, [round(v, 3) for v in f1_all(logits, labels)]))
        return result


def f1_all(logits, labels):
    seen = logits > 0
    return (2 * (seen & (labels > 0)).sum(0) / (seen.sum(0) + labels.sum(0)).clamp(min=1)).tolist()


def train(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    folder = os.path.join(HERE, "runs", args.name)
    os.makedirs(folder, exist_ok=True)
    checkpoint, log = os.path.join(folder, "checkpoint.pt"), os.path.join(folder, "log.jsonl")
    features = Features().to(device)
    torch.manual_seed(args.seed)
    model = GammaNetwork(LABELS, **SIZES[args.size]).to(device)
    if args.start:
        model.load_state_dict(torch.load(args.start, map_location=device, weights_only=True)["average"])
    teacher = GammaNetwork.load(args.teacher).to(device) if args.teacher else None
    assert teacher is None or teacher.labels == LABELS, "the teacher has other classes"
    average = copy.deepcopy(model).eval()   # moving average of the weights: it is the one that is used
    decay, rest = [], []
    for name, p in model.named_parameters():
        (decay if p.ndim > 1 and "position" not in name and "tokens" not in name else rest).append(p)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": rest, "weight_decay": 0.0}],
                                  lr=args.lr, betas=(0.9, 0.98), fused=cuda)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda)
    state = {"step": 0, "seconds": 0.0, "samples": 0}
    if os.path.exists(checkpoint):
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        average.load_state_dict(saved["average"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        print("going on from", state, flush=True)
    total = args.hours * 3600.0
    simulator = Simulator(device, args.seed + 1000 + state["step"], scenes=args.scenes)
    validation = Validation(device, features, args.validation, min(args.batch, 1024), max(2, args.scenes // 3))
    print(f"{args.name}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters on {device}", flush=True)
    start, base = time.time(), state["seconds"]
    saved_at = logged_at = time.time()
    sums, count = torch.zeros(3, device=device), 0

    def save():
        parts = {"model": model.state_dict(), "average": average.state_dict(), "optimizer": optimizer.state_dict(), "state": state}
        torch.save(parts, checkpoint + ".tmp")
        os.replace(checkpoint + ".tmp", checkpoint)

    def report(final=False):
        nonlocal count
        mean = (sums / max(count, 1)).tolist()
        if not all(math.isfinite(v) for v in mean):
            raise RuntimeError("the loss is not a number")
        result = {"step": state["step"], "samples": state["samples"], "hours": round(state["seconds"] / 3600, 3),
                  "train_loss": mean[0], "train_share": mean[1], "gradient": mean[2],
                  "speed": round(count * args.batch / max(time.time() - logged_at, 1e-9)), **validation(average, autocast)}
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "f1_by_class" or final}, ensure_ascii=False), flush=True)
        sums.zero_()
        count = 0
        return result

    while state["seconds"] < total:
        progress = state["seconds"] / total
        warm = min(1.0, (state["step"] + 1) / 1000)
        lr = args.lr * warm * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        simulator.refresh()
        batch = simulator.batch(args.batch)
        channels, scalars = features(batch.energies, batch.counts, batch.background, batch.factor)
        labels, share = batch.labels, batch.share
        if teacher is not None:
            with torch.no_grad(), autocast():
                answers = [torch.sigmoid(x.float()) for x in teacher(channels, scalars)]
            labels, share = (torch.lerp(a, b, TEACHER_WEIGHT) for a, b in zip((labels, share), answers))
        with autocast():
            logits, shares = model(channels, scalars)
        presence, share = losses(logits.float(), shares.float(), labels, share)
        loss = presence.mean() + SHARE_WEIGHT * share.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        state["step"] += 1
        state["samples"] += args.batch
        keep = min(0.9995, (1 + state["step"]) / (20 + state["step"]))
        with torch.no_grad():
            new, old = model.state_dict(), average.state_dict()
            floating = [k for k, v in old.items() if v.is_floating_point()]
            torch._foreach_lerp_([old[k] for k in floating], [new[k] for k in floating], 1 - keep)
        sums += torch.stack([presence.mean().detach(), share.mean().detach(), gradient.detach()])
        count += 1
        now = time.time()
        state["seconds"] = base + now - start
        if now - saved_at > args.save_every:
            report()
            save()
            saved_at = logged_at = time.time()
    report(final=True)
    save()
    average.export(os.path.join(folder, "network.npz"))
    print("finished", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scenes", type=int, default=40, help="scenes kept in memory for each detector and kind of sample")
    p.add_argument("--validation", type=int, default=32768, help="spectra to measure the progress with")
    p.add_argument("--save-every", type=float, default=300.0, help="seconds")
    p.add_argument("--teacher", help="network.npz of a larger network")
    p.add_argument("--start", help="checkpoint.pt of the same size whose weights are the first ones, instead of random ones")
    p.add_argument("--device")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        try:
            return train(args)
        except torch.cuda.OutOfMemoryError as error:
            print(error, flush=True)
            return NO_MEMORY
    batch = args.batch
    for attempt in range(100):
        code = subprocess.run([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--batch", str(batch), "--worker"]).returncode
        if code == 0:
            return None
        if code == NO_MEMORY:
            batch = max(args.batch // 2, int(0.8 * batch)) // 64 * 64 or batch
        print(f"stopped with an error; starting again ({attempt + 1}), {batch} spectra in each step", flush=True)
        time.sleep(15)
    return 1


if __name__ == "__main__":
    sys.exit(main())
