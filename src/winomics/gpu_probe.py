"""Report what a Colab runtime actually gives us, for compute planning.

Answers the questions `torch.dot` cannot: which accelerator was allocated, how
much memory is usable, whether the throughput matches the card's name, whether
ViennaRNA builds here, and what a transformer encoder of our target shape costs
per layer and per sample.

Every check is independent and failure is recorded rather than raised, so a
runtime without CUDA or without torch still produces a usable report.

Colab does not expose the compute-unit balance programmatically. Read it from
the resources panel and pass it in, so the report is self-contained:

    python3 gpu_probe.py --json report.json \\
        --account you@example.com --cu-before 1187.4 --cu-after 1185.1

Run:  python3 gpu_probe.py --json report.json
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

# Shape of the heaviest branch we are considering: RiNALMo-giga, 650.9M
# parameters, 1024 positions. Measuring at a shallower depth and reporting the
# per-layer increment lets us compute any configuration without guessing.
TARGET_HIDDEN = 1280
TARGET_HEADS = 20
TARGET_LAYERS = 33
TARGET_SEQLEN = 1024

# Our own data, for projecting the CPU-bound structure pass.
MEDIAN_SEQLEN = 606
N_SEQUENCES = 1686

PROBE_DEPTHS = (2, 4)
PROBE_BATCHES = (1, 4)

GIB = 1024 ** 3


def _runtime() -> dict:
    total, used, free = shutil.disk_usage("/")
    out = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "disk_free_gib": round(free / GIB, 1),
    }
    try:  # Linux only, and the number that matters for the ViennaRNA pass
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    out["ram_gib"] = round(int(line.split()[1]) / (1024 ** 2), 1)
                    break
    except OSError:
        pass
    return out


def _accelerator(torch) -> dict:
    if not torch.cuda.is_available():
        return {"available": False,
                "reason": "torch.cuda.is_available() is False — no GPU runtime"}
    i = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(i)
    free, total = torch.cuda.mem_get_info(i)
    return {
        "available": True,
        "name": props.name,
        "vram_total_gib": round(props.total_memory / GIB, 2),
        "vram_free_gib": round(free / GIB, 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "multiprocessors": props.multi_processor_count,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
    }


def _throughput(torch, size: int = 8192, repeats: int = 12) -> dict:
    """Large matmul in the best available precision.

    The achieved number separates the cards by more than their names do, and a
    figure far below the card's class is how a throttled instance shows up.
    """
    out = {}
    for label, dtype in (("bf16", getattr(torch, "bfloat16", None)),
                         ("fp16", torch.float16)):
        if dtype is None:
            continue
        if label == "bf16" and not torch.cuda.is_bf16_supported():
            out[label] = {"supported": False}
            continue
        try:
            a = torch.randn(size, size, device="cuda", dtype=dtype)
            b = torch.randn(size, size, device="cuda", dtype=dtype)
            for _ in range(3):  # warm up, let clocks settle
                a @ b
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(repeats):
                a @ b
            torch.cuda.synchronize()
            seconds = (time.perf_counter() - t0) / repeats
            flops = 2 * size ** 3
            out[label] = {"supported": True,
                          "seconds_per_matmul": round(seconds, 5),
                          "tflops": round(flops / seconds / 1e12, 1)}
            del a, b
            torch.cuda.empty_cache()
        except Exception as error:  # noqa: BLE001 — a failed probe is a result
            out[label] = {"supported": False, "error": repr(error)}
    out["matmul_size"] = size
    return out


def _memory_headroom(torch, block_gib: float = 1.0, limit: int = 128) -> dict:
    """Allocate in blocks until it fails, then give the memory back.

    Reports usable memory rather than nominal: Colab's own processes and the
    CUDA context both take a share of the card.
    """
    blocks, n = [], 0
    elements = int(block_gib * GIB // 2)  # fp16
    try:
        while n < limit:
            blocks.append(torch.empty(elements, device="cuda", dtype=torch.float16))
            n += 1
    except Exception:  # noqa: BLE001 — hitting the ceiling is the measurement
        pass
    peak = torch.cuda.max_memory_allocated() / GIB
    del blocks
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return {"usable_gib": round(n * block_gib, 1),
            "peak_allocated_gib": round(peak, 2),
            "hit_probe_limit": n >= limit}


def _encoder_cost(torch) -> dict:
    """Forward and backward through a transformer encoder of our target width.

    Measured at two depths and two batch sizes; the increments extrapolate to
    any configuration, which a single measurement does not. Attention memory
    grows with the square of the sequence length, so this is the check that
    decides whether a 1024-position encoder is trainable here at all.
    """
    from torch import nn

    results, failures = {}, {}
    for depth in PROBE_DEPTHS:
        for batch in PROBE_BATCHES:
            key = f"depth{depth}_batch{batch}"
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                layer = nn.TransformerEncoderLayer(
                    d_model=TARGET_HIDDEN, nhead=TARGET_HEADS,
                    dim_feedforward=TARGET_HIDDEN * 4,
                    batch_first=True, dtype=torch.float16, device="cuda")
                model = nn.TransformerEncoder(layer, num_layers=depth).cuda()
                x = torch.randn(batch, TARGET_SEQLEN, TARGET_HIDDEN,
                                device="cuda", dtype=torch.float16)
                model(x).float().mean().backward()
                torch.cuda.synchronize()
                results[key] = round(torch.cuda.max_memory_allocated() / GIB, 2)
                del model, layer, x
            except Exception as error:  # noqa: BLE001
                failures[key] = repr(error)[:200]
            finally:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

    out = {"peak_gib": results, "hidden": TARGET_HIDDEN, "heads": TARGET_HEADS,
           "seqlen": TARGET_SEQLEN, "precision": "fp16"}
    if failures:
        out["failed"] = failures

    a, b = (f"depth{PROBE_DEPTHS[0]}_batch1", f"depth{PROBE_DEPTHS[1]}_batch1")
    if a in results and b in results:
        per_layer = (results[b] - results[a]) / (PROBE_DEPTHS[1] - PROBE_DEPTHS[0])
        out["per_layer_gib_at_batch1"] = round(per_layer, 3)
        out["projected_gib_full_depth_batch1"] = round(
            results[a] + per_layer * (TARGET_LAYERS - PROBE_DEPTHS[0]), 1)
        out["projection_note"] = (
            f"linear in depth from the two measured points, for {TARGET_LAYERS} "
            "layers at batch 1; LoRA removes the optimiser state but not these "
            "activations, so treat it as the floor for full fine-tuning and as "
            "a close estimate for LoRA with gradient checkpointing off")
    c = f"depth{PROBE_DEPTHS[0]}_batch{PROBE_BATCHES[1]}"
    if a in results and c in results:
        out["per_sample_gib"] = round(
            (results[c] - results[a]) / (PROBE_BATCHES[1] - 1), 3)
    return out


def _vienna() -> dict:
    """ViennaRNA is where 14 minutes of our feature pipeline lives.

    Colab ships a newer Python than we pin, so whether the wheel exists here is
    a real question, and folding one long sequence tells us what a full pass
    would cost on this machine.
    """
    try:
        import RNA
    except Exception as error:  # noqa: BLE001
        return {"importable": False, "error": repr(error)[:200]}
    out = {"importable": True, "version": getattr(RNA, "__version__", "unknown")}
    try:
        import random

        # A pseudo-random sequence, not a repeat: a perfect repeat folds into an
        # unrealistically stable structure and is not representative. Folding is
        # cubic in length, so project from the median length of our data, not
        # from the maximum, or the estimate comes out several times too high.
        rng = random.Random(42)
        for label, n in (("median_606nt", MEDIAN_SEQLEN), ("max_1000nt", TARGET_SEQLEN)):
            seq = "".join(rng.choice("ACGU") for _ in range(n))
            t0 = time.perf_counter()
            fc = RNA.fold_compound(seq)
            _, mfe = fc.mfe()
            fc.exp_params_rescale(mfe)
            fc.pf()
            out[f"fold_{label}_seconds"] = round(time.perf_counter() - t0, 2)
        cores = os.cpu_count() or 1
        out["cores"] = cores
        out["projected_full_pass_minutes"] = round(
            out["fold_median_606nt_seconds"] * N_SEQUENCES / cores / 60, 1)
        out["projection_note"] = (
            f"{N_SEQUENCES} sequences over {cores} cores at the cost of one fold "
            "at the median length; measured 14 min on 8 local cores, so a figure "
            "near that here means the structure pass is affordable on this runtime")
    except Exception as error:  # noqa: BLE001
        out["fold_error"] = repr(error)[:200]
    return out


def probe(skip_encoder: bool = False) -> dict:
    report = {
        "status": "unknown",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime": _runtime(),
    }
    try:
        import torch
    except Exception as error:  # noqa: BLE001
        report["accelerator"] = {"available": False,
                                 "reason": f"torch not importable: {error!r}"}
        report["vienna"] = _vienna()
        report["status"] = "no_torch"
        return report

    report["accelerator"] = _accelerator(torch)
    if report["accelerator"]["available"]:
        report["throughput"] = _throughput(torch)
        report["memory"] = _memory_headroom(torch)
        if not skip_encoder:
            report["encoder_cost"] = _encoder_cost(torch)
        report["status"] = "passed"
    else:
        report["status"] = "no_cuda"
    report["vienna"] = _vienna()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path, metavar="PATH",
                        help="where to write the report")
    parser.add_argument("--account", help="Google account this session is charged to")
    parser.add_argument("--cu-before", type=float,
                        help="compute units remaining before the session")
    parser.add_argument("--cu-after", type=float,
                        help="compute units remaining after the session")
    parser.add_argument("--skip-encoder", action="store_true",
                        help="skip the transformer probe, the slowest check")
    args = parser.parse_args()

    report = probe(skip_encoder=args.skip_encoder)
    report["budget"] = {"account": args.account,
                        "cu_before": args.cu_before,
                        "cu_after": args.cu_after}
    if args.cu_before is not None and args.cu_after is not None:
        spent = args.cu_before - args.cu_after
        report["budget"]["cu_spent"] = round(spent, 3)
        if spent <= 0:
            report["budget"]["rate_note"] = "no spend recorded; re-read the panel"

    print(json.dumps(report, indent=2))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not all(v is not None for v in (args.account, args.cu_before, args.cu_after)):
        print("\nIncomplete for planning: pass --account, --cu-before and --cu-after.\n"
              "Colab does not expose the balance programmatically — read it from the\n"
              "resources panel before and after, and note which account is charged,\n"
              "since the budget is split across two.", file=sys.stderr)
    if report["status"] == "no_cuda":
        print("\nNo CUDA. Runtime -> Change runtime type -> Hardware accelerator.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
