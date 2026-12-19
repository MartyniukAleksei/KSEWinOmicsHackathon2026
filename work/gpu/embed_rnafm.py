"""M-C step 1: frozen RNA-FM embeddings for the 1686 training sequences.

Lane S4. Runs a forward pass of `multimolecule/rnafm` (99.5M params) over every
training sequence with `output_hidden_states=True` and saves two mean-poolings:

  last   mean over the last hidden layer
  midlate mean over the middle of the mid-late third of layers

Masked mean pooling only — padding tokens and the special tokens are excluded,
because sequences run 300-1000 nt and averaging over padding is wrong.

The script prints `max_position_embeddings` from the loaded config before it
runs, and asserts that no sequence was truncated. Length carries signal here
(harness/ml/03 section 4), so a silent truncation would be invisible in the metric.

LICENCE: multimolecule is AGPL-3.0. Weights are downloaded to the HuggingFace
cache, never into this repository, and nothing here commits them.

The pass costs ~23 minutes on 8 CPU cores, so it is written to resume: progress
goes to `<out>/rnafm_partial.npz` every `--checkpoint-every` batches, and a
restart skips the rows already done. Finished caches are left alone unless
`--force` is given. Write `--out` under `artifacts/` rather than a temp
directory — `artifacts/*` is gitignored except `oof_*.npy` and `folds.npz`, so
the caches stay out of commits without being at the mercy of a /tmp sweep.

Run it detached, so it outlives the session that started it. A bare `&` leaves
the process in the caller's process group and it dies with the caller, and macOS
ships no `setsid(1)`, so make the setsid call from Python:

    .venv/bin/python work/gpu/detach.py artifacts/embed_rnafm.log \\
      .venv/bin/python -u work/gpu/embed_rnafm.py --out artifacts/embed

Then poll the log; do not block on the pid.

Run:  .venv/bin/python work/gpu/embed_rnafm.py --out artifacts/embed
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"
MODEL_ID = "multimolecule/rnafm"


def pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked mean over the token axis. hidden (B, T, H), mask (B, T)."""
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="directory for the .npy caches")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N sequences")
    ap.add_argument("--checkpoint-every", type=int, default=20,
                    help="batches between partial-progress saves")
    ap.add_argument("--force", action="store_true",
                    help="recompute even if the finished caches are already there")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    final_last = os.path.join(args.out, "rnafm_last.npy")
    final_mid = os.path.join(args.out, "rnafm_midlate.npy")
    partial = os.path.join(args.out, "rnafm_partial.npz")
    if not args.force and os.path.exists(final_last) and os.path.exists(final_mid):
        print(f"{final_last} and {final_mid} already exist — nothing to do. "
              "Pass --force to recompute.")
        return

    import multimolecule  # noqa: F401  (registers the rnafm architecture)
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, output_hidden_states=True)
    model.eval()

    cfg = model.config
    n_layers = cfg.num_hidden_layers
    max_pos = getattr(cfg, "max_position_embeddings", None)
    print(f"model {MODEL_ID}")
    print(f"  num_hidden_layers        {n_layers}")
    print(f"  hidden_size              {cfg.hidden_size}")
    print(f"  max_position_embeddings  {max_pos}")
    print(f"  params                   {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    # "middle of the mid-late third of layers": hidden_states has n_layers+1
    # entries (embeddings + one per layer). The mid-late third of the layers is
    # layers [ceil(n/2), ceil(5n/6)); its middle is the layer at ~2n/3.
    lo = (n_layers + 1) // 2
    hi = (5 * n_layers + 5) // 6
    midlate_layers = list(range(lo, hi + 1))
    print(f"  midlate pooling over hidden_states layers {midlate_layers}")

    df = pd.read_csv(TRAIN_TSV, sep="\t")
    seqs = df.sequence.tolist()
    if args.limit:
        seqs = seqs[: args.limit]
    order = np.argsort([-len(s) for s in seqs])  # longest first: fail fast on OOM

    H = cfg.hidden_size
    out_last = np.zeros((len(seqs), H), dtype=np.float32)
    out_mid = np.zeros((len(seqs), H), dtype=np.float32)
    done = np.zeros(len(seqs), dtype=bool)

    if not args.force and os.path.exists(partial):
        with np.load(partial) as z:
            if z["last"].shape == out_last.shape:
                out_last, out_mid, done = z["last"], z["midlate"], z["done"]
                print(f"  resuming from {partial}: {int(done.sum())} rows already done")
            else:
                print(f"  ignoring {partial}: built for a different row count")

    def checkpoint() -> None:
        np.savez(partial + ".tmp.npz", last=out_last, midlate=out_mid, done=done)
        os.replace(partial + ".tmp.npz", partial)  # atomic: never a half-written cache

    t0 = time.time()
    truncated = 0
    with torch.inference_mode():
        for b in range(0, len(order), args.batch):
            idx = np.array([i for i in order[b : b + args.batch] if not done[i]])
            if idx.size == 0:
                continue
            batch = [seqs[i] for i in idx]
            enc = tok(batch, return_tensors="pt", padding=True)
            T = enc["input_ids"].shape[1]
            if max_pos is not None and T > max_pos:
                truncated += len(batch)
            longest = max(len(s) for s in batch)
            assert T >= longest + 1, (
                f"tokenizer returned {T} tokens for a {longest} nt sequence — "
                "input was truncated")
            out = model(**enc)
            hs = out.hidden_states
            # exclude special tokens (cls/eos/pad) from the mean
            mask = enc["attention_mask"].clone()
            sid = tok.all_special_ids
            for s in sid:
                mask[enc["input_ids"] == s] = 0
            out_last[idx] = pool(hs[-1], mask).float().numpy()
            out_mid[idx] = pool(
                torch.stack([hs[j] for j in midlate_layers]).mean(0), mask
            ).float().numpy()
            done[idx] = True
            if b % (args.batch * args.checkpoint_every) == 0:
                checkpoint()
                print(f"  {int(done.sum()):5d}/{len(order)}  T={T}  "
                      f"{time.time() - t0:6.1f}s", flush=True)

    assert truncated == 0, f"{truncated} sequences exceeded max_position_embeddings"
    assert done.all(), f"{int((~done).sum())} rows were never computed"
    np.save(final_last, out_last)
    np.save(final_mid, out_mid)
    if os.path.exists(partial):
        os.remove(partial)
    print(f"\nwrote {out_last.shape} and {out_mid.shape} to {args.out} "
          f"in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
