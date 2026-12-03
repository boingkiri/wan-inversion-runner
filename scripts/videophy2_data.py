#!/usr/bin/env python3
"""VideoPhy-2 data tools: build the video index, download videos (resumable), and write label tables.

  index    : HF metadata CSVs -> index_{test,train}.jsonl (one row per video, with the binary pc label)
  download : fetch every video_url in the index to <root>/<rel_path>; skips existing files, retries,
             appends one row per attempt-set to download_log.csv
  tables   : label tables (generator x binary label, pc histogram, is_hard, prompts) + download summary

Binary label rule (fixed by the plan): pc <= 2 -> 0 (violation / implausible), pc >= 4 -> 1 (plausible),
pc == 3 -> None (excluded). sa is kept as a covariate only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

HF_REPOS = {
    "test": ("videophysics/videophy2_test", "videophy2_test.csv"),
    "train": ("videophysics/videophy2_train", "videophy2_training.csv"),
}
LOG_FIELDS = ["vid", "split", "generator", "status", "http", "bytes", "seconds", "attempts", "error", "url", "time"]


def binary_label(pc: int):
    if pc <= 2:
        return 0
    if pc >= 4:
        return 1
    return None


def generator_of(row: dict) -> str:
    """Test has a model_name column; train only has the generator in the S3 folder name."""
    if isinstance(row.get("model_name"), str) and row["model_name"]:
        return row["model_name"]
    folder = row["video_url"].split("/")[-2].lower()
    for key, name in [("cogvideo", "cogvideo"), ("hunyuan", "hunyuan"), ("cosmos", "cosmos"),
                      ("wan", "wan"), ("videocrafter", "videocrafter"), ("sora", "sora")]:
        if key in folder:
            return name
    return folder


def cmd_index(args):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    root = Path(args.root)
    for split, (repo, fname) in HF_REPOS.items():
        csv_path = hf_hub_download(repo, fname, repo_type="dataset", revision=args.revision.get(split),
                                   local_dir=root / "hf" / repo.split("/")[1])
        df = pd.read_csv(csv_path)
        out = root / f"index_{split}.jsonl"
        with open(out, "w") as f:
            for i, row in enumerate(df.to_dict("records")):
                vid = f"{split}_{i:05d}"
                rec = {
                    "vid": vid, "split": split, "row": i,
                    "url": row["video_url"],
                    "rel_path": f"{split}/{vid}.mp4",
                    "generator": generator_of(row),
                    "pc": int(row["pc"]), "sa": int(row["sa"]),
                    "label": binary_label(int(row["pc"])),
                    "is_hard": int(row["is_hard"]),
                    "prompt_id": hashlib.sha1(row["caption"].encode()).hexdigest()[:12],
                    "action": row.get("action"), "category": row.get("category"),
                }
                f.write(json.dumps(rec) + "\n")
        print(f"{split}: {len(df)} rows -> {out}")


def read_index(paths):
    recs = []
    for p in paths:
        with open(p) as f:
            recs += [json.loads(l) for l in f if l.strip()]
    return recs


def fetch(rec, root: Path, retries: int, timeout: float):
    dst = root / rec["rel_path"]
    if dst.exists() and dst.stat().st_size > 0:
        return None  # already there: no log row
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    err, http, t0 = "", "", time.time()
    for attempt in range(1, retries + 1):
        t0 = time.time()
        try:
            url = urllib.parse.quote(rec["url"], safe=":/?&=%;,+@!$'()*~#")  # non-ASCII chars (e.g. \u2019) in some URLs
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research data fetch)"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                http = r.status
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            n = tmp.stat().st_size
            if n == 0:
                raise IOError("empty body")
            os.replace(tmp, dst)
            return dict(status="ok", http=http, bytes=n, seconds=round(time.time() - t0, 2), attempts=attempt, error="")
        except urllib.error.HTTPError as e:
            http, err = e.code, f"HTTP {e.code}"
            if e.code in (403, 404, 410):  # dead link: do not retry
                break
        except Exception as e:  # timeouts, resets
            err = f"{type(e).__name__}: {e}"[:200]
        time.sleep(min(2 ** attempt, 30))
    if tmp.exists():
        tmp.unlink()
    return dict(status="dead" if http in (403, 404, 410) else "error", http=http, bytes=0,
                seconds=round(time.time() - t0, 2), attempts=attempt, error=err)


def cmd_download(args):
    root = Path(args.root)
    recs = read_index(args.index)
    if args.limit:
        recs = recs[: args.limit]
    log_path = Path(args.log)
    new = not log_path.exists()
    lock = Lock()
    logf = open(log_path, "a", newline="")
    w = csv.DictWriter(logf, fieldnames=LOG_FIELDS)
    if new:
        w.writeheader()
    done = skipped = 0
    t_start, bytes_total = time.time(), 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, r, root, args.retries, args.timeout): r for r in recs}
        for fut in as_completed(futs):
            rec, res = futs[fut], fut.result()
            if res is None:
                skipped += 1
                continue
            done += 1
            bytes_total += res["bytes"]
            with lock:
                w.writerow({"vid": rec["vid"], "split": rec["split"], "generator": rec["generator"],
                            "url": rec["url"], "time": time.strftime("%Y-%m-%d %H:%M:%S"), **res})
                logf.flush()
            if done % 100 == 0:
                el = time.time() - t_start
                print(f"[{time.strftime('%H:%M:%S')}] fetched {done} (skipped {skipped}) "
                      f"{bytes_total / 1e9:.2f} GB in {el:.0f}s = {bytes_total / el / 1e6:.2f} MB/s", flush=True)
    el = time.time() - t_start
    print(f"download done: fetched {done}, skipped existing {skipped}, {bytes_total / 1e9:.2f} GB, "
          f"{el:.0f}s, {bytes_total / max(el, 1e-9) / 1e6:.2f} MB/s", flush=True)


def cmd_tables(args):
    import pandas as pd

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(read_index([root / f"index_{s}.jsonl" for s in ("test", "train")]))
    df["label_name"] = df.label.map({0: "violation", 1: "plausible"}).fillna("excluded_pc3")
    lab = df.pivot_table(index=["split", "generator"], columns="label_name", values="vid",
                         aggfunc="count", fill_value=0)
    lab["total"] = lab.sum(axis=1)
    lab.to_csv(out / "labels_by_generator.csv")
    pc = df.pivot_table(index=["split", "generator"], columns="pc", values="vid", aggfunc="count", fill_value=0)
    pc.to_csv(out / "pc_hist_by_generator.csv")
    hard = df.pivot_table(index=["split", "is_hard"], columns="label_name", values="vid", aggfunc="count",
                          fill_value=0)
    hard.to_csv(out / "is_hard_by_label.csv")
    summ = {s: {"rows": int((df.split == s).sum()),
                "distinct_prompts": int(df[df.split == s].prompt_id.nunique()),
                "violation": int(((df.split == s) & (df.label == 0)).sum()),
                "plausible": int(((df.split == s) & (df.label == 1)).sum()),
                "excluded_pc3": int(((df.split == s) & df.label.isna()).sum())}
            for s in ("test", "train")}
    summ["gate_train_each_ge_300"] = summ["train"]["violation"] >= 300 and summ["train"]["plausible"] >= 300
    # download status: the last log row per vid, plus existence on disk
    df["on_disk"] = [(root / p).exists() for p in df.rel_path]
    df["size_mb"] = [(root / p).stat().st_size / 1e6 if (root / p).exists() else 0.0 for p in df.rel_path]
    log = Path(args.log)
    if log.exists():
        lg = pd.read_csv(log).drop_duplicates("vid", keep="last").set_index("vid")
        df["status"] = df.vid.map(lg.status).fillna("not_attempted")
        df["seconds"] = df.vid.map(lg.seconds)
        df.loc[df.on_disk, "status"] = "ok"
        df["slow"] = df.on_disk & (df.size_mb * 1e6 / df.seconds.clip(lower=1e-3) < args.slow_bps)
        dl = df.groupby(["split", "generator"]).agg(
            n=("vid", "count"), alive=("on_disk", "sum"),
            dead=("status", lambda s: int((s == "dead").sum())),
            error=("status", lambda s: int((s == "error").sum())),
            not_attempted=("status", lambda s: int((s == "not_attempted").sum())),
            slow=("slow", "sum"), size_gb=("size_mb", lambda s: s.sum() / 1e3),
            mean_mb=("size_mb", lambda s: s[s > 0].mean()))
        dl.to_csv(out / "download_by_generator.csv")
        summ["download"] = {"alive": int(df.on_disk.sum()), "total": len(df),
                            "size_gb": round(df.size_mb.sum() / 1e3, 3),
                            "slow_threshold_bytes_per_s": args.slow_bps}
    with open(out / "label_summary.json", "w") as f:
        json.dump(summ, f, indent=2)
    print(lab.to_string(), "\n", json.dumps(summ, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index")
    a.add_argument("--root", default="data/videophy2")
    a.add_argument("--test-revision", default="90b81ffa54f565d9e40e83b7a2c247ba1dccfa2b")
    a.add_argument("--train-revision", default="5c2a69593b39d28a77ef2b9dbf7acbd2b9f38f6c")
    b = sub.add_parser("download")
    b.add_argument("--root", default="data/videophy2")
    b.add_argument("--index", nargs="+", required=True)
    b.add_argument("--log", default="data/videophy2/download_log.csv")
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--retries", type=int, default=4)
    b.add_argument("--timeout", type=float, default=60)
    b.add_argument("--limit", type=int, default=0, help="only the first N rows of the index (0 = all)")
    c = sub.add_parser("tables")
    c.add_argument("--root", default="data/videophy2")
    c.add_argument("--log", default="data/videophy2/download_log.csv")
    c.add_argument("--out", default="results/videophy2/s0")
    c.add_argument("--slow-bps", type=float, default=200e3, help="a fetch below this rate counts as slow")
    args = p.parse_args(argv)
    if args.cmd == "index":
        args.revision = {"test": args.test_revision, "train": args.train_revision}
    {"index": cmd_index, "download": cmd_download, "tables": cmd_tables}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
