"""Normalize and audit a MarineSAR scene retrieval pool archive."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
from zipfile import ZipFile

import av

CAPTION_FIELDS = ('species_level', 'action_level', 'environment_level')


def clock_seconds(value):
    h, m, s = map(int, value.split(':'))
    return 3600*h + 60*m + s


def write_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + chr(10))


def save_json(value, path):
    path.write_text(json.dumps(value, indent=2) + chr(10))


POOL_ID = re.compile(r'query_\d+')
THRESHOLD = 0.8


def archive_layout(archive):
    grouped = defaultdict(dict)
    for entry in archive.infolist():
        if entry.is_dir() or entry.filename.startswith('__MACOSX/'):
            continue
        parts = PurePosixPath(entry.filename).parts
        index = next(i for i, part in enumerate(parts) if POOL_ID.fullmatch(part))
        pool_id = parts[index]
        relative = '/'.join(parts[index + 1:])
        if relative in grouped[pool_id]:
            raise ValueError(f'Duplicate file {relative} in {pool_id}')
        grouped[pool_id][relative] = entry
    return grouped


def timestamps(row):
    return clock_seconds(row['start_time']), clock_seconds(row['end_time'])


def video_duration(archive, entry):
    with archive.open(entry) as content, av.open(content, format='mp4') as container:
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f'Invalid duration for {entry.filename}')
    return duration


def load_pool_scenes(archive, layout, durations, media):
    rows = {}
    video_ids = []
    for filename, entry in sorted(layout.items()):
        if not filename.startswith('videos/') or not filename.endswith('.mp4'):
            continue
        video_id = PurePosixPath(filename).name
        signature = entry.CRC, entry.file_size
        if video_id not in media:
            durations[video_id] = video_duration(archive, entry)
            media[video_id] = {'signature': signature, 'archive_member': entry.filename}
        if media[video_id]['signature'] != signature:
            raise ValueError(f'Conflicting archive content for {video_id}')
        video_ids.append(video_id)
        scene_filename = f'scenes_{video_id.removeprefix("video_").removesuffix(".mp4")}.json'
        for row in json.loads(archive.read(layout[f'scenes/{scene_filename}']))['data']:
            key = (video_id, row['start_frame'], row['end_frame'])
            if key in rows:
                raise ValueError(f'Duplicate scene key {key}')
            rows[key] = row
    return video_ids, rows


def build_pool(archive, pool_id, layout, durations, media):
    video_ids, original_scenes = load_pool_scenes(archive, layout, durations, media)
    queries, candidates = [], []
    for field in CAPTION_FIELDS:
        query_id = f'{pool_id}_{field}'
        record = json.loads(archive.read(layout[f'{query_id}.json']))
        seen = set()
        for rank, candidate in enumerate(record['gpt_retrieval'], start=1):
            video_id = candidate['video_id']
            key = (video_id, candidate['start_frame'], candidate['end_frame'])
            if key in seen:
                raise ValueError(f'Duplicate scene {key} in {query_id}')
            seen.add(key)
            start, end = timestamps(candidate)
            scene = original_scenes[key]
            if (start, end) != timestamps(scene):
                raise ValueError(f'Timestamps disagree for {key} in {query_id}')
            score = float(candidate['gpt_retrieval_score'])
            if not 0 <= score <= 1:
                raise ValueError(f'Invalid score for {key} in {query_id}')
            candidates.append({
                'query_id': query_id,
                'video_id': video_id,
                'start_seconds': start,
                'end_seconds': end,
                'source_rank': rank,
                'supplied_gpt_score': score,
                'supplied_score_label': int(score >= THRESHOLD),
                'caption_verification': scene['human_verify'].get(field),
            })
        for key in sorted(original_scenes.keys() - seen):
            scene = original_scenes[key]
            start, end = timestamps(scene)
            candidates.append({
                'query_id': query_id,
                'video_id': key[0],
                'start_seconds': start,
                'end_seconds': end,
                'source_rank': None,
                'supplied_gpt_score': None,
                'supplied_score_label': None,
                'caption_verification': scene['human_verify'].get(field),
            })
        queries.append({
            'pool_id': pool_id,
            'query_id': query_id,
            'field': field,
            'query': record['query'],
            'video_ids': video_ids,
            'candidate_count': len(original_scenes),
            'supplied_score_count': len(seen),
        })
    duration = sum(durations[video_id] for video_id in video_ids)
    return queries, candidates, len(original_scenes), duration


def summarize(queries, candidates, durations, pool_durations, scene_count):
    valid = [
        row for row in candidates
        if 0 <= row['start_seconds'] < min(row['end_seconds'], durations[row['video_id']])
    ]
    per_field = {}
    for field in CAPTION_FIELDS:
        corresponding = [
            row for row in candidates
            if row['query_id'].endswith(f'_{field}') and row['supplied_score_label'] is not None
        ]
        positive_queries = {row['query_id'] for row in corresponding if row['supplied_score_label']}
        per_field[field] = {
            'queries': sum(query['field'] == field for query in queries),
            'pairs': len(corresponding),
            'positive_pairs': sum(row['supplied_score_label'] for row in corresponding),
            'queries_with_positive_pair': len(positive_queries),
        }
    return {
        'pool_count': len(pool_durations),
        'videos_per_pool': sorted(set(len(query['video_ids']) for query in queries)),
        'video_placements': sum(len(query['video_ids']) for query in queries) // len(CAPTION_FIELDS),
        'unique_videos': len(durations),
        'unique_video_duration_seconds': round(sum(durations.values()), 3),
        'pool_duration_min_seconds': round(min(pool_durations), 3),
        'pool_duration_median_seconds': round(statistics.median(pool_durations), 3),
        'pool_duration_max_seconds': round(max(pool_durations), 3),
        'pool_scene_placements': scene_count,
        'queries': len(queries),
        'candidate_pairs': len(candidates),
        'supplied_scored_pairs': sum(row['supplied_gpt_score'] is not None for row in candidates),
        'playable_candidate_pairs': len(valid),
        'playable_scored_pairs': sum(row['supplied_gpt_score'] is not None for row in valid),
        'score_threshold': THRESHOLD,
        'pairs_with_score_at_threshold': sum(row['supplied_gpt_score'] == THRESHOLD for row in candidates),
        'checked_caption_fields': sum(row['caption_verification'] is not None for row in candidates),
        'invalid_candidate_intervals': len(candidates) - len(valid),
        'candidate_intervals_ending_past_video': sum(
            row['end_seconds'] > durations[row['video_id']] + 0.001 for row in candidates
        ),
        'per_field': per_field,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    queries, candidates, pool_durations = [], [], []
    durations, media = {}, {}
    scene_count = 0
    with ZipFile(args.archive) as archive:
        for pool_id, layout in sorted(archive_layout(archive).items()):
            pool_queries, pool_candidates, count, duration = build_pool(archive, pool_id, layout, durations, media)
            queries.extend(pool_queries)
            candidates.extend(pool_candidates)
            pool_durations.append(duration)
            scene_count += count

    summary = summarize(queries, candidates, durations, pool_durations, scene_count)
    videos = [
        {'video_id': video_id, 'duration_seconds': duration,
         'archive_member': media[video_id]['archive_member']}
        for video_id, duration in sorted(durations.items())
    ]
    write_jsonl(queries, args.out / 'queries.jsonl')
    write_jsonl(candidates, args.out / 'candidates.jsonl')
    write_jsonl(videos, args.out / 'videos.jsonl')
    save_json(summary, args.out / 'inventory.json')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
