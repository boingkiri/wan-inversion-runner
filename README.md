# wan-inversion-runner

Resumable feature extraction by flow inversion of **Wan2.1-T2V-1.3B** over the
[VideoPhy-2](https://github.com/Hritikbansal/videophy/tree/main/VIDEOPHY2) videos
(`videophysics/videophy2_test`, `videophysics/videophy2_train`, MIT).

The inversion is the official code of *The Invisible Hand of Physics*
([ParsaEsmati/videodiffusionphysics](https://github.com/ParsaEsmati/videodiffusionphysics), MIT),
cloned unmodified at a pinned commit by `startup.sh` (`run_inversion` / `invert_t2v`).
Settings: Euler 100 steps, flow_shift 3, CFG 1.0, empty prompt, bf16; each video resampled uniformly
to 49 frames over its full length and resized to 256x256 (no crop). Saved per video: token-mean
outputs of the 30 transformer blocks at inversion steps 0, 10, ..., 90, 99.

```bash
bash startup.sh                       # uv env, upstream code, Wan weights, video index
uv run python scripts/videophy2_data.py download --index data/videophy2/index_test.jsonl data/videophy2/index_train.jsonl
CUDA_VISIBLE_DEVICES=0 uv run python scripts/invert_videophy2.py run \
  --index data/videophy2/index_test.jsonl data/videophy2/index_train.jsonl \
  --video-root data/videophy2 --out-dir out --shard 0 --num-shards 4
uv run python scripts/invert_videophy2.py merge --out-dir out --merged merged
```

Videos are downloaded from their original `video_url`s; nothing is re-hosted here.
Output: `out/<vid>/step_NNNN/block_outputs.pt` (30, 1, 1536), `meta.json` (done marker),
`merged/features.npy` (N, 11, 30, 1536) float32 with `merged/index.jsonl`.
