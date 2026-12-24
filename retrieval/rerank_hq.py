"""Score MarineSAR scene candidates using Qwen3-VL-Reranker-8B on one GPU."""

import argparse
from collections import defaultdict
from contextlib import closing
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile


MODEL_ID = 'Qwen/Qwen3-VL-Reranker-8B'
MODEL_REVISION = 'b212dc8c91a8164aef1ea2de9c1a867611e75c04'
FPS = 2.0
MAX_FRAMES = 96
CONTEXT_LIMIT = 32768
THRESHOLD = 0.8
FIELDS = ('species_level', 'action_level', 'environment_level')


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_pairs(directory, pool):
    queries = {row['query_id']: row for row in read_jsonl(directory / 'queries.jsonl')
               if pool is None or row['pool_id'] == pool}
    if not queries:
        raise ValueError(f'No queries found for {pool or "this dataset"}')
    videos = {row['video_id']: row for row in read_jsonl(directory / 'videos.jsonl')}
    pairs = []
    invalid = 0
    for pair_id, row in enumerate(read_jsonl(directory / 'candidates.jsonl'), start=1):
        if row['query_id'] not in queries:
            continue
        query = queries[row['query_id']]
        if not (query.get('query') or '').strip():
            continue
        video = videos[row['video_id']]
        if row['video_id'] not in query['video_ids']:
            raise ValueError(f'Candidate {pair_id} is outside its query pool')
        clip_end = min(row['end_seconds'], video['duration_seconds'])
        if not 0 <= row['start_seconds'] < clip_end:
            invalid += 1
            continue
        pairs.append(dict(row, pair_id=pair_id, clip_end_seconds=clip_end,
                          pool_id=query['pool_id'], field=query['field'], query=query['query']))
    if not pairs:
        raise ValueError('No playable candidate pairs found')
    return pairs, videos, invalid


def load_model_spec(upstream_dir):
    os.environ['FORCE_QWENVL_VIDEO_READER'] = 'decord'
    sys.path.insert(0, str(upstream_dir.resolve()))
    import torch
    from src.models import qwen3_vl_reranker as upstream

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This run requires a CUDA GPU with bfloat16 support')
    settings = {
        'model': MODEL_ID,
        'revision': MODEL_REVISION,
        'runner_sha256': digest(Path(__file__)),
        'upstream_sha256': digest(Path(upstream.__file__)),
        'packages': {name: version(name) for name in
                     ('torch', 'transformers', 'qwen-vl-utils', 'decord')},
        'video_reader': 'decord',
        'fps': FPS,
        'max_frames': MAX_FRAMES,
        'context_limit': CONTEXT_LIMIT, 'visual_budget': 24576,
        'empty_queries': 'excluded',
        'dtype': 'bfloat16',
        'attention': 'sdpa',
    }
    return torch, upstream.Qwen3VLReranker, settings


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_checkpoint(db, settings):
    db.execute('CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, config TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS scores (pair_id INTEGER PRIMARY KEY, score REAL)')
    config = json.dumps(settings, sort_keys=True)
    with db:
        db.execute('INSERT OR IGNORE INTO settings VALUES (1, ?)', (config,))
        saved = db.execute('SELECT config FROM settings WHERE id = 1').fetchone()[0]
        if saved != config:
            raise ValueError('The checkpoint uses different inputs or settings. Use another --out directory.')
    return dict(db.execute('SELECT pair_id, score FROM scores'))


def score_clip(model, row, video):
    messages = model.format_mm_instruction(query_text=row['query'], doc_video=str(video),
                                           fps=FPS, max_frames=MAX_FRAMES)
    (clip,) = (element for message in messages for element in message['content']
               if element['type'] == 'video')
    clip.update(total_pixels=24576*1024,video=str(video), video_start=row['start_seconds'], video_end=row['clip_end_seconds'])
    inputs = model.tokenize([messages])
    if 'pixel_values_videos' not in inputs or 'video_grid_thw' not in inputs:
        raise RuntimeError('Qwen did not decode the candidate video')
    ids = inputs['input_ids'][0]
    if len(ids) > CONTEXT_LIMIT or row['query'] not in model.processor.tokenizer.decode(ids, skip_special_tokens=True):
        raise RuntimeError(f"Invalid context or missing query for pair {row['pair_id']} ({len(ids)} tokens)")
    print('AUDIT',row['pair_id'],len(ids),int(inputs['video_grid_thw'][0][0])*2,flush=True)
    (score,) = model.compute_scores(inputs.to(model.model.device))
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f'Invalid Qwen relevance score: {score}')
    return score


def score_pending(db, scores, pairs, videos, archive, out, torch, model_class):
    by_video = defaultdict(list)
    for row in pairs:
        if row['pair_id'] not in scores:
            by_video[row['video_id']].append(row)
    count = sum(len(rows) for rows in by_video.values())
    if not count:
        return {'new_pairs': 0}

    print(f'Loading {MODEL_ID} on {torch.cuda.get_device_name()}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    model = model_class(MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, max_length=CONTEXT_LIMIT,
                        attn_implementation='sdpa')
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    started = perf_counter()
    processed = 0
    timings = []
    with TemporaryDirectory(dir=out) as tmp, torch.inference_mode():
        for video_id, rows in by_video.items():
            video = Path(tmp) / video_id
            with archive.open(videos[video_id]['archive_member']) as source, video.open('wb') as target:
                shutil.copyfileobj(source, target)
            for row in rows:
                pair_started = perf_counter()
                try:
                    score = score_clip(model, row, video.resolve())
                except Exception as exc:
                    raise RuntimeError(f'Pair {row["pair_id"]}, {row["query_id"]}, {video_id}, '
                                       f'{row["start_seconds"]}–{row["clip_end_seconds"]} s failed') from exc
                timings.append(perf_counter() - pair_started)
                with db:
                    db.execute('INSERT INTO scores VALUES (?, ?)', (row['pair_id'], score))
                scores[row['pair_id']] = score
                processed += 1
                if processed == 1 or processed % 10 == 0 or processed == count:
                    print(f'Scored {processed}/{count} pending pairs', flush=True)
            video.unlink()

    elapsed = perf_counter() - started
    gib = 1024 ** 3
    return {
        'gpu': torch.cuda.get_device_name(),
        'gpu_total_gib': torch.cuda.get_device_properties(0).total_memory / gib,
        'gpu_peak_allocated_gib': torch.cuda.max_memory_allocated() / gib,
        'gpu_peak_reserved_gib': torch.cuda.max_memory_reserved() / gib,
        'model_load_seconds': load_seconds,
        'scoring_wall_seconds': elapsed,
        'new_pairs': count,
        'seconds_per_pair_including_io': elapsed / count,
        'median_inference_seconds_per_pair': statistics.median(timings),
    }


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def retrieval_metrics(query_rankings):
    judged = [[row for row in ranking if row['supplied_score_label'] is not None]
              for ranking in query_rankings]
    judged = [ranking for ranking in judged if ranking]
    references = [[row['supplied_score_label'] for row in ranking] for ranking in judged]
    positive = [labels for labels in references if any(labels)]
    tp = fp = fn = 0
    for ranking in judged:
        for row in ranking:
            reference, prediction = row['supplied_score_label'], row['predicted_label']
            tp += reference == prediction == 1
            fp += reference == 0 and prediction == 1
            fn += reference == 1 and prediction == 0

    result = {
        'queries': len(query_rankings),
        'queries_with_reference': len(judged),
        'queries_with_reference_positive': len(positive),
        'reference_pairs': sum(map(len, judged)),
        'reference_positive_pairs': tp + fn,
        'mrr': ratio(sum(1 / (labels.index(1) + 1) for labels in positive), len(positive)),
        'precision_at_score_threshold': ratio(tp, tp + fp),
        'recall_at_score_threshold': ratio(tp, tp + fn),
        'true_positives': tp,
        'false_positives': fp,
        'false_negatives': fn,
    }
    for k in (1, 5, 10):
        result[f'hit_at_{k}'] = ratio(sum(any(labels[:k]) for labels in positive), len(positive))
        result[f'recall_at_{k}'] = ratio(sum(sum(labels[:k]) / sum(labels) for labels in positive), len(positive))
    return result


def rank_pairs(pairs, scores):
    by_query = defaultdict(list)
    for row in pairs:
        score = scores[row['pair_id']]
        by_query[row['query_id']].append(dict(row, score=score, predicted_label=int(score >= THRESHOLD)))
    for ranking in by_query.values():
        ranking.sort(key=lambda row: (-row['score'], row['video_id'], row['start_seconds'], row['end_seconds']))
        for rank, row in enumerate(ranking, start=1):
            row['rank'] = rank
    return by_query


def write_results(out, scope, pairs, scores, settings, input_counts, performance):
    by_query = rank_pairs(pairs, scores)
    rankings = list(by_query.values())
    ranking_path = out / f'rankings-{scope}.jsonl'
    with ranking_path.open('w') as output:
        for ranking in rankings:
            for row in ranking:
                output.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {
        'settings': settings,
        'inputs': input_counts,
        'performance': performance,
        'evaluation': {
            'reference': 'Provided GPT scores >= 0.8. Unjudged pairs are excluded from metrics.',
            'prediction_threshold': THRESHOLD,
            'overall': retrieval_metrics(rankings),
            'by_field': {field: retrieval_metrics([rows for rows in rankings if rows[0]['field'] == field])
                         for field in FIELDS},
        },
    }
    summary_path = out / f'summary-{scope}.json'
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Rankings: {ranking_path}\nSummary: {summary_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Directory with the three JSONL manifests')
    parser.add_argument('--archive', type=Path, required=True, help='ZIP containing the manifest video members')
    parser.add_argument('--pool', help='One pool ID, e.g. query_00001. Default: all pools.')
    parser.add_argument('--out', type=Path, help='Directory for the SQLite checkpoint and results')
    parser.add_argument('--upstream', type=Path, help='Official Qwen3-VL-Embedding checkout')
    parser.add_argument('--check-inputs', action='store_true', help='Validate dataset paths and count pairs without a GPU')
    args = parser.parse_args()
    if not args.check_inputs and (args.out is None or args.upstream is None):
        parser.error('--out and --upstream are required when scoring')

    pairs, videos, invalid = load_pairs(args.data, args.pool)
    video_ids = {row['video_id'] for row in pairs}
    input_counts = {
        'pools': len({row['pool_id'] for row in pairs}),
        'queries': len({row['query_id'] for row in pairs}),
        'videos_with_candidates': len(video_ids),
        'playable_pairs': len(pairs),
        'invalid_pairs': invalid,
        'reference_pairs': sum(row['supplied_score_label'] is not None for row in pairs),
    }
    with ZipFile(args.archive) as archive:
        media = {video_id: archive.getinfo(videos[video_id]['archive_member']) for video_id in video_ids}
        print(json.dumps(input_counts, indent=2), flush=True)
        if args.check_inputs:
            return

        torch, model_class, settings = load_model_spec(args.upstream)
        settings['manifests_sha256'] = {name: digest(args.data / name)
                                       for name in ('queries.jsonl', 'candidates.jsonl', 'videos.jsonl')}
        scope = pairs[0]['pool_id'] if args.pool else 'all'
        scope = Path(scope).name
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / '.run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with closing(sqlite3.connect(args.out / f'scores-{scope}.sqlite3')) as db:
                digest_media = hashlib.sha256()
                for video_id, info in sorted(media.items()):
                    digest_media.update(f'{video_id} {info.CRC} {info.file_size}\n'.encode())
                settings['media_crc_and_size'] = digest_media.hexdigest()
                scores = open_checkpoint(db, settings)
                performance = score_pending(db, scores, pairs, videos, archive, args.out, torch, model_class)
                previous_summary = args.out / f'summary-{scope}.json'
                if not performance['new_pairs'] and previous_summary.exists():
                    performance = json.loads(previous_summary.read_text())['performance']
                write_results(args.out, scope, pairs, scores, settings, input_counts, performance)


if __name__ == '__main__':
    main()
