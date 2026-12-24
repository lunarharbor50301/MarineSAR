# MarineSAR

**A Scene-Level Benchmark for Marine Video Summarization and Cross-Video Retrieval**

Liu Shangchen · Student ID: 21324540 · HKUST · CSIT 6910 Independent Project

A species can appear several times in a recording. A viewer making a summary may need a particular occurrence, while a viewer searching a collection may want several examples. MarineSAR evaluates these two decisions on separate datasets.

| Task | Input | Output | Model |
| --- | --- | --- | --- |
| Query-guided key segment selection | One video and one description | Start and end times | VideoJev-4B |
| Cross-video retrieval | One query and a pool of ten videos | Ranked scenes with video IDs, times and scores | Qwen3-VL-Reranker-8B |

Key segment selection is the component of extractive video summarization evaluated here.

## Try both dashboards

From the repository root, run the following commands on macOS or Linux with Python 3.10 or newer. No GPU, model download or dataset is needed.

```bash
python3 demo.py
python3 -m unittest discover -s tests
```

Open the two generated HTML files in a browser.

- `build/demo/selection.html` — switch between short and long videos and compare predicted intervals with the reference.
- `build/demo/retrieval.html` — switch query types and inspect the ranked scenes and reference labels.

The demo uses **synthetic examples** to illustrate the interfaces. The tables below report the actual experiments. See [Reproduction instructions](REPRODUCE.md) to run the models and build the dashboards with authorized data.

## Key segment selection

Each event was queried three times, once per annotation field. The table reports mean temporal intersection over union (IoU) across paired events.

| Split | Videos | Events | Species | Action | Environment |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 93 | 488 | 75.95% | 82.30% | 85.67% |
| Long | 100 | 2,976 | 41.48% | 51.81% | 63.81% |

Environment descriptions produced the highest mean IoU on both splits. In long videos the difference from species queries was 22.33 percentage points. These descriptions can include the animal and its behavior as well as the surrounding habitat.

## Cross-video retrieval

The retrieval dataset contains 100 pools and 442 distinct videos. The reranker scored 15,037 playable query–scene pairs. Of these, 15,028 had a reference score. A supplied GPT score of at least 0.8 defines a reference match. Qwen scores determine the ranking.

| Eligible queries | Hit@1 | Hit@5 | Hit@10 | MRR |
| ---: | ---: | ---: | ---: | ---: |
| 295 | 69.83% | 91.53% | 96.27% | 0.7931 |

For 270 of 295 queries, the first five results contained a matching scene. Hit@K measures whether any match occurs in the first K judged scenes. Mean reciprocal rank (MRR) averages the reciprocal rank of the first match. Both measures use queries with at least one reference match.

## Repository guide

- [Data checks and VideoJev evaluation](local_repro/) — video duration checks, paired queries, pool preparation and the comparison dashboard.
- [Qwen retrieval](retrieval/) — candidate scoring, checkpoint recovery, ranking metrics and the retrieval dashboard.
- [Aggregate results](results/metrics.json) — metrics by split and query field, computed with [summarize.py](summarize.py).
- [Setup and commands](REPRODUCE.md) — separate model environments, input layouts and evaluation commands.

The repository contains project code and aggregate results. Source videos, annotations, model weights and signed documents are excluded. The upstream [VideoJev](https://github.com/MCG-NJU/VideoJev) and [Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding) projects provide the model implementations.
