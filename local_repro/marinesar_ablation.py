"""Evaluate MarineSAR localization with separate or combined annotation fields."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

from local_repro.marinesar import (
    CAPTION_FIELDS, CONTEXT, FIRST_TURN_BUDGET, FPS, THRESHOLD, encode_video, prepare,
)
from timejev.engine import save_json, setup, sha256
from timejev.temporal import interval_iou, metrics
from timejev.user_data import load_manifest


COMBINED = 'combined'


def paired_groups(manifest):
    groups = defaultdict(list)
    excluded = []
    for row in load_manifest(manifest):
        prompts = {field: (row['captions'].get(field) or '').strip() for field in CAPTION_FIELDS}
        missing = [field for field, text in prompts.items() if not text]
        if missing:
            excluded.append(dict(id=row['id'], missing_fields=missing))
            continue
        groups[row['video_key']].append(dict(row, captions=prompts))
    return groups, excluded


def predict_conditions(model, processor, rows, conditions=CAPTION_FIELDS):
    import torch

    inputs = {
        field: [dict(id=row['id'], video_key=row['video_key'], task=row['task'],
                     query=row['query'] if field == COMBINED else row['captions'][field])
                for row in rows]
        for field in dict.fromkeys((*CAPTION_FIELDS, *conditions))
    }
    # Use the longest single-field query to plan one shared visual geometry.
    # Suffix IDs only for this budget calculation, where they must be unique.
    budget_rows = [
        dict(row, id=f"{row['id']}/{field}", query=item['query'])
        for field in CAPTION_FIELDS for row, item in zip(rows, inputs[field])
    ]
    features, record, audit = encode_video(model, processor, budget_rows)
    cases = [dict(id=row['id'], is_main=row['is_main'], reference_seconds=row['spans'],
                  conditions={}) for row in rows]
    for field in conditions:
        questions = inputs[field]
        started = time.monotonic()
        raw = model.predict_features(processor, features, record, questions,
                                     context=CONTEXT, threshold=THRESHOLD)
        torch.cuda.synchronize()
        if [item['id'] for item in raw] != [question['id'] for question in questions]:
            raise ValueError(f'Missing or out-of-order predictions for {record["video_key"]}/{field}')
        for case, question, prediction in zip(cases, questions, raw):
            interval = prediction['interval']
            case['conditions'][field] = dict(query=question['query'], predicted_seconds=interval,
                iou=max(interval_iou(interval, span) for span in case['reference_seconds']))
        print(f'{record["video_key"]} {field}: {time.monotonic()-started:.1f}s', flush=True)
    return cases, audit


def evaluate(checkpoint, manifest, out, combined_against=None):
    import torch
    from transformers import AutoModel, AutoProcessor

    groups, excluded = paired_groups(manifest)
    if not groups:
        raise ValueError('No paired evaluation examples')
    conditions = (COMBINED,) if combined_against else CAPTION_FIELDS
    settings = dict(
        manifest_sha256=sha256(manifest),
        checkpoint_id=json.loads((checkpoint / 'config.json').read_text())['checkpoint_id'],
        conditions=list(conditions), context=CONTEXT, first_turn_budget=FIRST_TURN_BUDGET,
        fps=FPS, threshold=THRESHOLD, total_videos=len(groups),
        total_events=sum(map(len, groups.values())), excluded_events=excluded,
    )
    baselines = {}
    if combined_against:
        baseline_settings = json.loads((combined_against / 'settings.json').read_text())
        if baseline_settings != dict(settings, conditions=list(CAPTION_FIELDS)):
            raise ValueError('The combined run must use the same manifest and settings as the single-field run')
        for video_key, group in groups.items():
            baseline = json.loads((combined_against / 'videos' / f'{video_key}.json').read_text())
            baseline_cases = baseline['cases']
            if [case['id'] for case in baseline_cases] != [row['id'] for row in group]:
                raise ValueError(f'Paired event order changed for {video_key}')
            for case, row in zip(baseline_cases, group):
                captions = row['captions']
                if (case['reference_seconds'] != row['spans'] or case['is_main'] != row['is_main']
                        or any(case['conditions'][field]['query'] != captions[field] for field in CAPTION_FIELDS)
                        or row['query'] != ' '.join(captions[field] for field in CAPTION_FIELDS)):
                    raise ValueError(f'Paired labels or captions changed for {row["id"]}')
            baselines[video_key] = {key: baseline[key] for key in ('frames', 'duration', 'frame_size', 'visual_tokens')}
    settings_path = out / 'settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError('Existing results use different inputs')
    save_json(settings, settings_path)
    print(f'{settings["total_videos"]} videos, {settings["total_events"]} paired events', flush=True)
    _, _, device = setup(20260924)
    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    model, loading = AutoModel.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True,
        dtype='auto', device_map={'': str(device)}, attn_implementation='flash_attention_2',
        output_loading_info=True)
    if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(f'Unexpected checkpoint load result: {loading}')
    model.prepare_for_inference()
    collected = []
    with torch.inference_mode():
        for index, (video_key, group) in enumerate(groups.items(), 1):
            path = out / 'videos' / f'{video_key}.json'
            if path.exists():
                report = json.loads(path.read_text())
                if [case['id'] for case in report['cases']] != [row['id'] for row in group]:
                    raise ValueError(f'Saved evaluation coverage mismatch for {video_key}')
            else:
                print(f'[{index}/{len(groups)}] {video_key}, {len(group)} events', flush=True)
                started = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                cases, audit = predict_conditions(model, processor, group, conditions)
                if combined_against and audit != baselines[video_key]:
                    raise ValueError(f'Visual preprocessing changed for {video_key}')
                report = dict(video_key=video_key, cases=cases, **audit, seconds=time.monotonic()-started,
                              peak_gpu_bytes=torch.cuda.max_memory_allocated())
                save_json(report, path)
                print(f'Saved {video_key} in {report["seconds"]:.1f}s; peak '
                      f'{report["peak_gpu_bytes"]/2**30:.2f} GiB', flush=True)
            collected.extend(report['cases'])
    subsets = dict(all=collected, main=[case for case in collected if case['is_main']],
                   other=[case for case in collected if not case['is_main']])
    scores = {
        name: {field: metrics([case['conditions'][field]['predicted_seconds'] for case in cases],
                              [dict(spans=case['reference_seconds']) for case in cases])
               for field in conditions}
        for name, cases in subsets.items() if cases
    }
    save_json(dict(**settings, scores=scores), out / 'summary.json')
    print(json.dumps(scores, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--split', choices=('short', 'long'), default='short')
    for name in ('archives', 'media', 'out'):
        prep.add_argument(f'--{name}', type=Path, required=True)
    run = commands.add_parser('evaluate')
    for name in ('checkpoint', 'manifest', 'out'):
        run.add_argument(f'--{name}', type=Path, required=True)
    run.add_argument('--combined-against', type=Path, help='Completed single-field run to match')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.archives, args.media, args.out, splits=(args.split,))
    else:
        evaluate(args.checkpoint, args.manifest, args.out, args.combined_against)


if __name__ == '__main__':
    main()
