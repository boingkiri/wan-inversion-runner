#!/usr/bin/env python3
"""Resumable Wan2.1-T2V-1.3B inversion of VideoPhy-2 videos (exp_002 feature format).

  run   : invert the videos of one shard of the queue (index jsonl), one folder per video:
          <out>/<vid>/step_NNNN/block_outputs.pt (30, 1, 1536) + noise_latent.pt + meta.json.
          A video whose meta.json carries "vid" is done and is skipped.
  merge : stack the per-video folders into <merged>/features.npy (N, n_steps, 30, 1536) float32
          + index.jsonl (row order, labels) + steps.json.

The inversion itself is the official ``videodiffusionphysics`` ``run_inversion`` (T2V branch, ``invert_t2v``),
called once per video. Only the frame loading differs from ``inference.py``: every video is resampled uniformly
to ``--num-frames`` over its full length (``resize_and_time_align``) and resized straight to size x size
(no center crop; aspect distortion accepted). Videos shorter than --num-frames repeat frames uniformly
(the official code pads the end with the last frame). Prompt is empty, CFG 1.0, Euler, 100 steps, scheduler flow_shift
from the checkpoint (3.0), bf16.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WAN_REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
WAN_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
CAPTURE_STEPS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]


def read_index(paths):
    recs = []
    for p in paths:
        with open(p) as f:
            recs += [json.loads(l) for l in f if l.strip()]
    return recs


def is_done(out_dir: Path, vid: str) -> bool:
    m = out_dir / vid / "meta.json"
    if not m.exists():
        return False
    try:
        return json.loads(m.read_text()).get("vid") == vid
    except json.JSONDecodeError:
        return False


def shard_of(vid: str, num_shards: int) -> int:
    return zlib.crc32(vid.encode()) % num_shards


def load_frames(path: str, num_frames: int, size: int):
    """(C, T, H, W) uint8 -> (1, C, num_frames, size, size) float in [0, 1]; returns (images, n_src_frames)."""
    import cv2
    import numpy as np
    import torch
    from torchvision.transforms import v2
    from data_pipeline.data_modules import resize_and_time_align

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cv2 could not open {path}")
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"cv2 read 0 frames from {path}")
    imgs = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).contiguous()  # (C, T, H, W) uint8
    src_shape = list(imgs.shape)
    # Uniform resampling over the full length for every video. For T >= num_frames this is exactly the
    # official resize_and_time_align index rule; for shorter videos (e.g. VideoCrafter, 32 frames) it repeats
    # frames uniformly instead of padding the end with the last frame.
    idx = torch.linspace(0, imgs.shape[1] - 1, num_frames).long()
    imgs = resize_and_time_align(imgs[:, idx], num_frames, v2.Resize((size, size), antialias=True))
    return imgs.unsqueeze(0).float() / 255.0, src_shape


class _OneBatch:
    """Minimal iterable that run_inversion accepts in place of a DataLoader (it reads len(.dataset))."""

    def __init__(self, batch):
        self.batch, self.dataset = batch, [None]

    def __iter__(self):
        yield self.batch


def cmd_run(args):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(Path(args.vdp_dir).resolve()))
    import torch
    import inference as vdp  # official videodiffusionphysics driver

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    out_dir, root = Path(args.out_dir), Path(args.video_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir or out_dir / "_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"shard{args.shard}of{args.num_shards}"
    vlog = open(log_dir / f"{tag}.jsonl", "a")

    recs = read_index(args.index)
    if args.vids:
        want = set(Path(args.vids).read_text().split())
        recs = [r for r in recs if r["vid"] in want]
    recs = [r for r in recs if shard_of(r["vid"], args.num_shards) == args.shard]
    missing = [r for r in recs if not (root / r["rel_path"]).exists()]
    todo = [r for r in recs if (root / r["rel_path"]).exists() and not is_done(out_dir, r["vid"])]
    print(f"[{tag}] queue {len(recs)}: todo {len(todo)}, done {len(recs) - len(todo) - len(missing)}, "
          f"video missing {len(missing)}", flush=True)
    for r in missing:
        vlog.write(json.dumps({"vid": r["vid"], "status": "missing_video", "time": time.strftime("%F %T")}) + "\n")
    vlog.flush()
    if not todo:
        print(f"[{tag}] SHARD DONE ok=0 failed=0 (nothing to do)", flush=True)
        return

    ckpt = args.ckpt_dir
    if ckpt is None:
        from huggingface_hub import snapshot_download
        ckpt = snapshot_download(WAN_REPO, revision=WAN_REVISION, local_files_only=True)
    t0 = time.time()
    pipeline = vdp.load_t2v_pipeline(Path(ckpt), None, "bfloat16")
    load_s = time.time() - t0
    print(f"[{tag}] pipeline loaded in {load_s:.1f}s from {ckpt}", flush=True)

    n_ok = n_fail = 0
    for r in todo:
        vid, t0 = r["vid"], time.time()
        try:
            images, src_shape = load_frames(str(root / r["rel_path"]), args.num_frames, args.size)
            t_load = time.time() - t0
            batch = {"images": images, "prompts": [""], "paths": [vid],
                     "labels": torch.tensor([-1 if r["label"] is None else int(r["label"])])}
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            vdp.run_inversion(
                pipeline=pipeline, dataloader=_OneBatch(batch), output_dir=out_dir,
                negative_prompt="", num_inference_steps=args.steps, guidance_scale=1.0,
                height=args.size, width=args.size, num_frames=args.num_frames,
                capture_steps=set(args.capture_steps), capture_blocks=None, integrator="euler",
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sec = time.time() - t0
            meta_p = out_dir / vid / "meta.json"
            meta = json.loads(meta_p.read_text())
            meta.update({k: r.get(k) for k in ("vid", "split", "url", "rel_path", "generator", "pc", "sa",
                                                "is_hard", "prompt_id")})
            meta.update({"binary_label": r["label"], "src_shape_CTHW": src_shape,
                         "resize": "stretch_no_crop", "wan_revision": WAN_REVISION,
                         "capture_steps": sorted(args.capture_steps)})
            tmp = meta_p.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta, indent=2))
            os.replace(tmp, meta_p)  # meta.json with "vid" = done marker
            n_ok += 1
            rec = {"vid": vid, "status": "ok", "seconds": round(sec, 2), "load_seconds": round(t_load, 2),
                   "src_shape": src_shape, "time": time.strftime("%F %T")}
            if torch.cuda.is_available():
                rec["max_mem_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                rec["max_mem_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            print(f"[{tag}] DONE {vid} {sec:.1f}s", flush=True)
        except Exception as e:  # one bad video must not stop the shard
            n_fail += 1
            rec = {"vid": vid, "status": "failed", "error": f"{type(e).__name__}: {e}"[:500],
                   "time": time.strftime("%F %T")}
            print(f"[{tag}] FAILED {vid}: {rec['error']}", flush=True)
            traceback.print_exc()
        vlog.write(json.dumps(rec) + "\n")
        vlog.flush()
    print(f"[{tag}] SHARD DONE ok={n_ok} failed={n_fail} load_s={load_s:.1f}", flush=True)


def cmd_merge(args):
    import numpy as np
    import torch

    out_dir, merged = Path(args.out_dir), Path(args.merged)
    merged.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for d in out_dir.iterdir() if d.is_dir() and is_done(out_dir, d.name))
    steps = args.capture_steps
    first = torch.load(dirs[0] / f"step_{steps[0]:04d}" / "block_outputs.pt")
    n_blocks, dim = first.shape[0], first.shape[-1]
    feats = np.lib.format.open_memmap(merged / "features.npy", mode="w+", dtype=np.float32,
                                      shape=(len(dirs), len(steps), n_blocks, dim))
    n_nan = 0
    with open(merged / "index.jsonl", "w") as f:
        for i, d in enumerate(dirs):
            for j, s in enumerate(steps):
                x = torch.load(d / f"step_{s:04d}" / "block_outputs.pt").float().reshape(n_blocks, dim)
                n_nan += int((~torch.isfinite(x)).any())
                feats[i, j] = x.numpy()
            meta = json.loads((d / "meta.json").read_text())
            f.write(json.dumps({"row": i, **{k: meta.get(k) for k in (
                "vid", "split", "generator", "pc", "sa", "binary_label", "is_hard", "prompt_id", "url")}}) + "\n")
    feats.flush()
    (merged / "steps.json").write_text(json.dumps({"capture_steps": steps, "n_blocks": n_blocks, "dim": dim,
                                                   "token_mean": True, "dtype": "float32"}))
    print(f"merged {len(dirs)} videos -> {merged}/features.npy {feats.shape}; non-finite (video, step) = {n_nan}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--index", nargs="+", required=True, help="index_{test,train}.jsonl (the queue)")
    a.add_argument("--video-root", required=True, help="dir that rel_path in the index is relative to")
    a.add_argument("--out-dir", required=True)
    a.add_argument("--log-dir", default=None, help="per-video jsonl logs (default <out-dir>/_logs)")
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--num-shards", type=int, default=1)
    a.add_argument("--vids", default=None, help="optional file of vids to restrict the queue to")
    a.add_argument("--tag", default=None, help="log name (default shard<i>of<n>)")
    a.add_argument("--vdp-dir", default=os.environ.get("VDP_DIR", str(REPO / "videodiffusionphysics")))
    a.add_argument("--ckpt-dir", default=None, help="Wan diffusers dir (default: pinned HF snapshot in the cache)")
    a.add_argument("--num-frames", type=int, default=49)
    a.add_argument("--size", type=int, default=256)
    a.add_argument("--steps", type=int, default=100)
    a.add_argument("--capture-steps", type=int, nargs="+", default=CAPTURE_STEPS)
    m = sub.add_parser("merge")
    m.add_argument("--out-dir", required=True)
    m.add_argument("--merged", required=True)
    m.add_argument("--capture-steps", type=int, nargs="+", default=CAPTURE_STEPS)
    args = p.parse_args(argv)
    {"run": cmd_run, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
