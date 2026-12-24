"""Prepare MarineSAR labels and run VideoJev caption-conditioned localization."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from zipfile import ZipFile

from timejev.engine import save_json, sha256
from timejev.rgb_media import probe_video_geometry
from timejev.temporal import interval_iou, metrics
from timejev.user_data import load_manifest, write_jsonl


CAPTION_FIELDS = ('species_level', 'action_level', 'environment_level')
CONTEXT = 147456
FIRST_TURN_BUDGET = 114688
FPS = 4.0
THRESHOLD = 0.25
END_TIME_TOLERANCE = 2.0


def clock_seconds(value):
    hours, minutes, seconds = map(int, value.split(':'))
    return hours * 3600 + minutes * 60 + seconds


def prepare(archives, media, out, splits=('short', 'long')):
    rows = []
    inventory = {}
    issues = []
    for split, prefix in (('short', ''), ('long', 'long_')):
        if split not in splits:
            continue
        videos = {p.stem.removeprefix('video_'): p.resolve() for p in (media / split).glob('video_*.mp4')}
        entries = {}
        with ZipFile(archives / f'{prefix}merge_scenes.zip') as archive:
            for name in archive.namelist():
                match = re.fullmatch(r'(?:long_)?merge_scenes/scenes_(\d+)\.json', name)
                if match:
                    key = match[1]
                    if key in entries:
                        raise ValueError(f'Duplicate label for {split}/{key}')
                    entries[key] = json.loads(archive.read(name))['data']
        if len(entries) != 100 or not videos or videos.keys() - entries.keys():
            raise ValueError(f'Unexpected {split} labels or video names')
        duration_ends, actual_durations, counts = [], [], []
        empty_fields = dict.fromkeys(CAPTION_FIELDS, 0)
        overlaps = 0
        aligned_videos = 0
        invalid_scene_count = 0
        invalid_main_count = 0
        for key, scenes in sorted(entries.items()):
            if sum(scene['is_main'] is True for scene in scenes) != 1:
                raise ValueError(f'Expected one main scene for {split}/{key}')
            scenes = sorted(scenes, key=lambda scene: clock_seconds(scene['start_time']))
            duration_ends.append(max(clock_seconds(scene['end_time']) for scene in scenes))
            counts.append(len(scenes))
            overlaps += sum(clock_seconds(b['start_time']) < clock_seconds(a['end_time'])
                            for a, b in zip(scenes, scenes[1:]))
            for scene in scenes:
                for field in CAPTION_FIELDS:
                    empty_fields[field] += not bool(scene['gpt_caption'].get(field))
            if key not in videos:
                continue
            path = videos[key]
            _, _, duration = probe_video_geometry(path)
            actual_durations.append(duration)
            invalid = [scene for scene in scenes if not
                       0 <= clock_seconds(scene['start_time']) < min(clock_seconds(scene['end_time']), duration)]
            invalid_scene_count += len(invalid)
            invalid_main_count += sum(scene['is_main'] is True for scene in invalid)
            annotated_end = duration_ends[-1]
            if invalid or abs(annotated_end - duration) > END_TIME_TOLERANCE:
                issues.append(dict(split=split, video=f'video_{key}.mp4', duration=duration,
                                   annotation_end=annotated_end, scene_count=len(scenes),
                                   invalid_scenes=[dict(start=scene['start_time'], end=scene['end_time'],
                                                        is_main=scene['is_main']) for scene in invalid]))
                continue
            aligned_videos += 1
            for scene_index, scene in enumerate(scenes):
                start = clock_seconds(scene['start_time'])
                end = min(clock_seconds(scene['end_time']), duration)
                descriptions = {field: scene['gpt_caption'].get(field) for field in CAPTION_FIELDS}
                query = ' '.join(text.strip() for text in descriptions.values() if text and text.strip())
                if not query:
                    raise ValueError(f'Empty caption for {split}/{key}/{scene_index}')
                rows.append(dict(id=f'{split}/{key}/{scene_index}', video_key=f'{split}/{key}',
                                 video_path=os.path.relpath(path, out.resolve()), duration=duration,
                                 task='grounding', query=query, spans=[[start, end]],
                                 captions=descriptions, is_main=scene['is_main'], split=split))
        inventory[split] = dict(videos=len(entries), local_videos=len(videos), scenes=sum(counts),
                                main_scenes=len(entries), approximate_mean_seconds=statistics.mean(duration_ends),
                                approximate_min_seconds=min(duration_ends), approximate_max_seconds=max(duration_ends),
                                media_mean_seconds=statistics.mean(actual_durations),
                                media_min_seconds=min(actual_durations), media_max_seconds=max(actual_durations),
                                media_total_seconds=sum(actual_durations),
                                videos_passing_duration_check=aligned_videos,
                                invalid_scenes=invalid_scene_count, invalid_main_scenes=invalid_main_count,
                                labelled_overlapping_scene_pairs=overlaps, missing_caption_fields=empty_fields,
                                verified_caption_fields=sum(value is not None for scenes in entries.values()
                                    for scene in scenes for value in scene['human_verify'].values()))
    write_jsonl(rows, out / 'scenes.jsonl')
    write_jsonl([row for row in rows if row['is_main']], out / 'main.jsonl')
    save_json(dict(reference='Published start_time/end_time in merged video seconds',
                   end_time_tolerance_seconds=END_TIME_TOLERANCE,
                   multiple_choice_labels=False, splits=inventory), out / 'inventory.json')
    save_json(issues, out / 'timing_issues.json')
    print(json.dumps(inventory, indent=2))


def encode_video(model, processor, rows):
    import torch
    from transformers.image_utils import SizeDict
    from timejev.rgb_data import geometry, text_lengths
    from timejev.rgb_media import fingerprint, sampled_chunks, timeline

    row = rows[0]
    width, height, duration = probe_video_geometry(row['video_path'])
    record = dict(video_key=row['video_key'], frames=math.ceil(duration * FPS),
                  fps=FPS, effective_fps=FPS, sampled_duration=duration, original_hw=[height, width],
                  source=dict(kind='video', path=row['video_path'], identity=fingerprint(row['video_path'])))
    first, _ = text_lengths(processor, record, rows)
    shape = geometry(record, max(first) + 63, minimum=1024, capacity=FIRST_TURN_BUDGET)
    if shape is None:
        raise ValueError(f"No geometry fits the paper's input budget for {row['video_key']}")
    record = timeline(dict(record, **shape))
    vp = processor.video_processor
    h, w = record['grid_thw'][1:]
    size = SizeDict(height=shape['processed_hw'][0], width=shape['processed_hw'][1])
    features = []
    for frames in sampled_chunks(record):
        resized = vp.resize(frames, size=size, resample=vp.resample)
        native = vp(videos=[resized], do_resize=False, do_sample_frames=False, return_tensors='pt')
        grid = native['video_grid_thw']
        if grid[0, 1:].tolist() != [h, w]:
            raise ValueError('Native video grid differs from the planned geometry')
        features.append(model.encode_video(native['pixel_values_videos'].bfloat16(), grid))
    features = torch.cat(features)
    if len(features) != record['tokens']:
        raise ValueError('Native encoding did not cover the planned video')
    torch.cuda.synchronize()
    audit = dict(frames=record['frames'], duration=duration, frame_size=shape['processed_hw'],
                 visual_tokens=record['tokens'])
    return features, record, audit


def predict_video(model, processor, rows):
    import torch

    features, record, audit = encode_video(model, processor, rows)
    inputs = [{key: row[key] for key in ('id', 'task', 'query')} for row in rows]
    encode_complete = time.monotonic()
    predictions = model.predict_features(processor, features, record, inputs, context=CONTEXT, threshold=THRESHOLD)
    torch.cuda.synchronize()
    audit['query_seconds'] = time.monotonic() - encode_complete
    return predictions, audit


def evaluate(checkpoint, manifest, out):
    import torch
    from transformers import AutoModel, AutoProcessor
    from timejev.engine import setup

    rows = load_manifest(manifest)
    groups = defaultdict(list)
    for row in rows:
        groups[row['video_key']].append(row)
    settings = dict(manifest_sha256=sha256(manifest), checkpoint_id=json.loads(
        (checkpoint / 'config.json').read_text())['checkpoint_id'], context=CONTEXT,
        first_turn_budget=FIRST_TURN_BUDGET, fps=FPS, threshold=THRESHOLD)
    settings_path = out / 'settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError('Existing results use different input settings')
    save_json(settings, settings_path)
    _, _, device = setup(20260924)
    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    model, loading = AutoModel.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True,
        dtype='auto', device_map={'': str(device)}, attn_implementation='flash_attention_2', output_loading_info=True)
    if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(f'Unexpected checkpoint load result: {loading}')
    model.prepare_for_inference()
    collected = []
    with torch.inference_mode():
        for video_key, group in groups.items():
            path = out / 'videos' / f'{video_key}.json'
            if path.exists():
                report = json.loads(path.read_text())
            else:
                print(f'Running {video_key}: {len(group)} queries, {group[0]["duration"]:.1f} seconds', flush=True)
                started = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                raw, audit = predict_video(model, processor, group)
                if [item['id'] for item in raw] != [item['id'] for item in group]:
                    raise ValueError(f'Question coverage mismatch for {video_key}')
                cases = []
                for row, pred in zip(group, raw):
                    cases.append(dict(id=row['id'], split=row['split'], is_main=row['is_main'], captions=row['captions'],
                        reference_seconds=row['spans'], predicted_seconds=pred['interval'],
                        iou=max(interval_iou(pred['interval'], span) for span in row['spans'])))
                report = dict(video_key=video_key, cases=cases, **audit, seconds=time.monotonic()-started,
                              peak_gpu_bytes=torch.cuda.max_memory_allocated())
                save_json(report, path)
                print(f'{video_key}: {report["seconds"]:.1f} seconds, peak {report["peak_gpu_bytes"]/2**30:.2f} GiB', flush=True)
            collected.extend(report['cases'])
    summary = {}
    for split in ('short', 'long'):
        for subset in ('all', 'main', 'other'):
            cases = [c for c in collected if c['split'] == split and
                     (subset == 'all' or c['is_main'] == (subset == 'main'))]
            if cases:
                summary[f'{split}/{subset}'] = metrics([c['predicted_seconds'] for c in cases],
                                                       [dict(spans=c['reference_seconds']) for c in cases])
    save_json(dict(**settings, total_videos=len(groups), scores=summary), out / 'summary.json')
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    prep = subcommands.add_parser('prepare')
    for name in ('archives', 'media', 'out'):
        prep.add_argument(f'--{name}', type=Path, required=True)
    run = subcommands.add_parser('evaluate')
    for name in ('checkpoint', 'manifest', 'out'):
        run.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.archives, args.media, args.out)
    else:
        evaluate(args.checkpoint, args.manifest, args.out)


if __name__ == '__main__':
    main()
