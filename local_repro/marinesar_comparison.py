"""Build a single English dashboard for the MarineSAR single-field evaluation."""

import argparse
import json
from pathlib import Path


FIELDS = {'species_level', 'action_level', 'environment_level'}


def evaluation_data(run, split):
    summary = json.loads((run / 'summary.json').read_text())
    videos = []
    for path in sorted((run / 'videos' / split).glob('*.json')):
        report = json.loads(path.read_text())
        cases = report['cases']
        if any(set(case['conditions']) != FIELDS for case in cases):
            raise ValueError(f'Unexpected condition in {report["video_key"]}')
        videos.append(dict(video_key=report['video_key'], duration=report['duration'], cases=cases))
    count = sum(len(video['cases']) for video in videos)
    if (len(videos), count) != (summary['total_videos'], summary['total_events']):
        raise ValueError(f'{split} video reports do not match their summary')
    return videos


def render(short_run, long_run, output):
    data = dict(short=evaluation_data(short_run, 'short'), long=evaluation_data(long_run, 'long'))
    template = Path(__file__).with_name('marinesar_comparison.html').read_text()
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.html.tmp')
    temporary.write_text(template.replace('/* DATASET */', payload, 1))
    temporary.replace(output)
    for split, videos in data.items():
        print(f'{split}: {len(videos)} videos, {sum(len(video["cases"]) for video in videos)} events')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('short-run', 'long-run', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    render(args.short_run, args.long_run, args.output)


if __name__ == '__main__':
    main()
