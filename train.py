"""Run the fixed Granite experiment. All paths name local model/data artifacts."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from granite import Projection, load_granite
from native import trace_launches
from transformers import AutoTokenizer


def dataset(model_dir, data_dir):
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    def read(split, limit):
        tokens = []
        files = sorted(Path(data_dir).glob(split + "-*.parquet"))
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=256, columns=["text"]
            ):
                paragraphs = [s for s in batch.column(0).to_pylist() if s.strip()]
                for ids in tok(paragraphs, add_special_tokens=False, verbose=False)[
                    "input_ids"
                ]:
                    tokens.extend(ids)
                    tokens.append(tok.eos_token_id)
                if len(tokens) >= limit:
                    return torch.tensor(tokens[:limit], dtype=torch.long)
        raise ValueError(f"insufficient {split} tokens: {len(tokens)}")

    # Each input sequence has a separate next-token label for its last position.
    return read("train", 384 * 2048 + 1), read("validation", 4097)


def sequences(tokens, start, batch):
    t = tokens[start : start + batch * 512 + 1].cuda()
    return t[:-1].view(batch, 512), t[1:].view(batch, 512)


def loss(model, x, y):
    logits = model(input_ids=x, use_cache=False).logits
    return F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())


@torch.no_grad()
def evaluate(model, tokens):
    model.eval()
    vals = []
    choices = []
    hooks = []
    for layer in model.model.layers:
        hooks.append(
            layer.block_sparse_moe.router.register_forward_hook(
                lambda _, args, out: choices.append(out[2].to(torch.uint8).cpu())
            )
        )
    try:
        for start in range(0, len(tokens) - 1, 512):
            vals.append(loss(model, *sequences(tokens, start, 1)).item())
    finally:
        for h in hooks:
            h.remove()
        model.train()
    return sum(vals) / len(vals), torch.stack(choices)


def comparison(routes, other):
    overlap = (routes[..., None] == other[..., None, :]).any(-1).float().mean().item()
    counts = torch.bincount(routes.flatten().long(), minlength=40)
    return dict(top8_overlap=overlap, expert_assignments=counts.tolist())


class AdapterAdam:
    """BF16 state; per-parameter AdamW arithmetic in temporary FP32."""

    def __init__(self, params):
        self.params = list(params)
        self.state = {}
        self.step_id = 0

    @torch.no_grad()
    def step(self):
        self.step_id += 1
        for p in self.params:
            grad = p.grad
            if grad is None:
                continue
            if p not in self.state:
                self.state[p] = (torch.zeros_like(p), torch.zeros_like(p))
            mean, var = self.state[p]
            g = grad.float()
            m = mean.float().lerp_(g, 0.1)
            v = var.float().mul_(0.999).addcmul_(g, g, value=0.001)
            mean.copy_(m)
            var.copy_(v)
            update = (m / (1 - 0.9**self.step_id)) / (
                (v / (1 - 0.999**self.step_id)).sqrt() + 1e-8
            )
            p.copy_(p.float() * (1 - 1e-6) - 1e-4 * update)
            p.grad = None


def backward_step(model, train, start, mb):
    values = []
    for offset in range(0, 4, mb):
        v = loss(model, *sequences(train, start + offset * 512, mb)) / (4 // mb)
        v.backward()
        values.append(v.detach())
    return sum(values).item()


def save_atomic(obj, path):
    tmp = path.with_suffix(".pending")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--resume", type=int, default=0, choices=range(4))
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4))
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--trace", action="store_true", help="Collect one GPU backward-step trace"
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    def event(name, **fields):
        entry = dict(event=name, **fields)
        print(json.dumps(entry), flush=True)
        with (args.out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")

    torch.manual_seed(71)
    train, val = dataset(args.model, args.data)
    model = load_granite(args.model, not args.bf16, empty=bool(args.resume))
    projections = [
        p for p in model.modules() if isinstance(p, Projection) and hasattr(p, "a")
    ]
    base_keys = {key for key in model.state_dict() if not key.endswith((".a", ".b"))}
    if not args.bf16:
        for k, t in model.state_dict().items():
            if (
                k in base_keys
                and t.numel()
                and t.is_floating_point()
                and not k.endswith(("global_scale", ".g"))
            ):
                raise ValueError(
                    f"unexpected full-precision persistent weight {k} {t.shape}"
                )
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(
            args.out / f"round-{args.resume}.pt", map_location="cpu", weights_only=True
        )
        if checkpoint["steps"] != args.steps or checkpoint["bf16"] != args.bf16:
            raise ValueError("resume configuration mismatch")
        assert set(checkpoint["master"]) == base_keys
        model.load_state_dict(checkpoint["master"], strict=False)
    model.train()
    baseline, routes = evaluate(model, val)
    save_atomic(routes, args.out / f"baseline-routes-{args.resume}.pt")
    event(
        "resume_evaluation" if args.resume else "baseline",
        loss=baseline,
        ppl=math.exp(baseline),
    )
    if checkpoint and abs(checkpoint["loss"] - baseline) > 1e-5:
        raise ValueError("checkpoint reload changed loss")
    if args.resume == args.rounds:
        return
    # Synchronization on loss.item covers all forward and backward GPU kernels.
    if checkpoint:
        mb = checkpoint["microbatch"]
    elif args.microbatch:
        mb = args.microbatch
    else:
        times = {}
        for batch in (1, 2, 4):
            try:
                model.zero_grad(set_to_none=True)
                backward_step(model, train, 0, batch)
                measurements = []
                for _ in range(2):
                    model.zero_grad(set_to_none=True)
                    start = time.perf_counter()
                    backward_step(model, train, 0, batch)
                    measurements.append(time.perf_counter() - start)
                times[batch] = sum(measurements) / len(measurements)
                event("microbatch", tokens=batch * 512, tokens_s=2048 / times[batch])
            except torch.OutOfMemoryError:
                event("microbatch_oom", tokens=batch * 512)
            finally:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        mb = min(times, key=times.get)
    for r in range(args.resume, args.rounds):
        torch.manual_seed(1000 + r)
        for p in projections:
            p.reset()
        opt = AdapterAdam(p for p in model.parameters() if p.requires_grad)
        torch.cuda.reset_peak_memory_stats()
        for step in range(args.steps):
            start = time.perf_counter()
            pos = (r * args.steps + step) * 2048
            if args.trace and r == 0 and step == 0:
                with trace_launches() as launches:
                    value = backward_step(model, train, pos, mb)
                torch.cuda.synchronize()
                origin = launches[0][0]
                trace = [
                    dict(
                        **info,
                        start_ms=origin.elapsed_time(start_event),
                        elapsed_ms=start_event.elapsed_time(end_event),
                    )
                    for start_event, end_event, info in launches
                ]
                (args.out / "native-trace.json").write_text(json.dumps(trace))
                event(
                    "trace", native_gpu_launches=len(trace), source="CUDA stream events"
                )
            else:
                value = backward_step(model, train, pos, mb)
            if not math.isfinite(value):
                raise RuntimeError("nonfinite loss")
            opt.step()
            torch.cuda.synchronize()
            event(
                "step",
                round=r + 1,
                step=step + 1,
                loss=value,
                tokens_s=2048 / (time.perf_counter() - start),
            )
        before, pre = evaluate(model, val)
        event("premerge", round=r + 1, loss=before)
        torch.manual_seed(9000 + r)
        changes = [p.merge() for p in projections]
        if not args.bf16:
            changed = sum(pair[0] for pair in changes).item()
            total = sum(pair[1] for pair in changes)
            event(
                "packed_updates",
                round=r + 1,
                codes_changed=changed,
                adapted_elements=total,
                fraction=changed / total,
            )
        after, post = evaluate(model, val)
        event(
            "postmerge",
            round=r + 1,
            loss=after,
            ppl=math.exp(after),
            delta=after - before,
            peak_bytes=torch.cuda.max_memory_allocated(),
            **comparison(post, pre),
        )
        state = {k: v.cpu() for k, v in model.state_dict().items() if k in base_keys}
        save_atomic(
            dict(
                master=state,
                round=r + 1,
                loss=after,
                microbatch=mb,
                steps=args.steps,
                bf16=args.bf16,
            ),
            args.out / f"round-{r + 1}.pt",
        )
        del state


if __name__ == "__main__":
    main()
