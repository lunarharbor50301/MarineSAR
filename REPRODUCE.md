# Reproducing the experiments

Use the repository root as the working directory. The two model environments use different Transformers versions. Run the GPU steps in separate Linux environments. Obtain the MarineSAR archives from the project team with permission. The offline demo in the README is independent of these steps.

## 1. VideoJev key segment selection

Use Python 3.12 and a CUDA PyTorch installation with compatible FlashAttention 2, causal-conv1d and Flash Linear Attention builds. Follow the [VideoJev setup](https://github.com/MCG-NJU/VideoJev) for GPU-specific dependencies. The pinned Python overlay is provided below.

```bash
git clone https://github.com/MCG-NJU/VideoJev.git vendor/VideoJev
git -C vendor/VideoJev checkout 7f8b38aa7df67721303cdc61f06d8435f3c7db89
python -m pip install -r localization-requirements.txt
source vendor/VideoJev/scripts/env.sh
```

Place the complete [VideoJev-4B checkpoint](https://huggingface.co/ZhuYuhan/VideoJev-4B) in `models/VideoJev-4B`. The runner loads the checkpoint locally with custom model code enabled. Review the upstream files before use.

Use the original short split and the revised long split. Keep the source IDs and annotation ZIP structure intact.

```text
data/marinesar/archives/merge_scenes.zip
data/marinesar/videos/short/video_XXXXX.mp4
data/marinesar-revised/archives/long_merge_scenes.zip
data/marinesar-revised/videos/long/video_XXXXX.mp4
```

```bash
set -e
for split in short long; do
  src=data/marinesar
  if [ "$split" = long ]; then src=data/marinesar-revised; fi
  python -m local_repro.marinesar_ablation prepare --split "$split" \
    --archives "$src/archives" --media "$src/videos" --out "runs/$split"
  python -m local_repro.marinesar_ablation evaluate \
    --checkpoint models/VideoJev-4B --manifest "runs/$split/scenes.jsonl" --out "runs/$split"
done
python -m local_repro.marinesar_comparison --short-run runs/short \
  --long-run runs/long --output runs/comparison/dashboard.html
```

Each split expects 100 annotation records. Scenes must intersect playable video time. The final annotation endpoint must be within two seconds of the measured duration. Inspect `inventory.json` and `timing_issues.json`. The paired evaluation excludes events with any missing field. Use the ablation entry point above for the three separate queries.

VideoJev uses 4 FPS, a 147,456-token context, a first-turn budget of 114,688 tokens and a decision threshold of 0.25. Reported hits require temporal IoU ≥ 0.5. Keep the dashboard in the indicated directory for relative playback paths.

## 2. Qwen cross-video retrieval

Switch to a fresh environment with a BF16-capable CUDA GPU. The experiment used PyTorch 2.8.0 with CUDA 12.8, SDPA and Decord. Install the matching torchvision build as well.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r retrieval-requirements.txt
git clone https://github.com/QwenLM/Qwen3-VL-Embedding.git vendor/Qwen
archive=data/pool__l_short_s_small.zip
python -m local_repro.marinesar_pool --archive "$archive" --out runs/pool
python -m retrieval.rerank_hq --data runs/pool --archive "$archive" --check-inputs
python -m retrieval.rerank_hq --data runs/pool --archive "$archive" \
  --upstream vendor/Qwen --out runs/retrieval
python -m retrieval.dashboard --data runs/pool \
  --rankings runs/retrieval/rankings-all.jsonl --output runs/view/index.html
```

Use the full pool ZIP including query JSON files, scene metadata and MP4 members. The preparation step writes three manifests and an inventory. Expected counts are 297 nonempty queries, 31 invalid intervals after query filtering, 15,037 playable pairs and 15,028 judged pairs. Nine unjudged pairs are scored but omitted from ranking metrics. Two queries with no labeled match are omitted from Hit@K and MRR.

The runner loads [Qwen3-VL-Reranker-8B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B) at revision `b212dc8c91a8164aef1ea2de9c1a867611e75c04`. The upstream file `src/models/qwen3_vl_reranker.py` used in the run had SHA-256 `7f55d5598d0e93585dcd9de7cad522756bb9eed7b1e783a66f8d53a1f7f47e6c`. Check this if upstream code changes.

Each candidate uses 2 FPS, up to 96 frames across the interval, a 24,576 visual token budget and a 32,768-token context. Scores are checkpointed in SQLite. Repeat the same command to resume. For a pilot, add `--pool query_00001` and use a separate output directory. The dashboard expects the full run. Add `--archive "$archive"` to the dashboard command to extract local playback files.

Ranks use descending Qwen scores with ties broken by video ID, start and end. The runner also exports exploratory threshold diagnostics. They do not affect the ranking or the reference labels.

## 3. Recompute the report metrics

After both runs, use Python 3.10+ without GPU dependencies.

```bash
python3 summarize.py --short runs/short --long runs/long \
  --rankings runs/retrieval/rankings-all.jsonl > runs/metrics.json
```

Compare with [the original aggregate metrics](results/metrics.json). Localization values are fractions in JSON and percentages in the report. The command reads stored per-event IoUs and ranked scenes without rerunning inference.
