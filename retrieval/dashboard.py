"""Convert the ranked JSONL export to an offline dashboard."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile
from .rerank_hq import read_jsonl, retrieval_metrics


def build(data, rankings, output, archive=None):
    videos = {v['video_id']: v for v in read_jsonl(data / 'videos.jsonl')}
    if any(not re.fullmatch(r'video_[0-9]{5}\.mp4', v) for v in videos):
        raise ValueError('Unexpected video filename')
    groups = defaultdict(list)
    for row in read_jsonl(rankings):
        groups[row['query_id']].append(row)
    pools = {}
    for q in read_jsonl(data / 'queries.jsonl'):
        pid = q['pool_id']
        p = pools.setdefault(pid, dict(id=int(pid[-5:]), qs={}, duration=sum(
            videos[i]['duration_seconds'] for i in q['video_ids'])))
        a = sorted(groups.get(q['query_id'], []), key=lambda x: x['rank'])
        rows = [[x['video_id'][6:11], x['start_seconds'], x['clip_end_seconds'],
                 x['score'], x['supplied_gpt_score']] for x in a]
        judged = [x for x in rows if x[4] is not None]
        hits = [i for i,x in enumerate(judged, 1) if x[4] >= .8]
        p['qs'][q['field'].split('_')[0]] = dict(
            text=q['query'], rows=rows, rank=hits[0] if hits else None, n=len(hits))
    if any(q['query'] and q['query'].strip() and q['query_id'] not in groups
           for q in read_jsonl(data / 'queries.jsonl')):
        raise ValueError('Use rankings for the full set of non-empty queries')
    output.parent.mkdir(parents=True, exist_ok=True)
    if archive:
        folder = output.parent / 'videos'
        folder.mkdir(exist_ok=True)
        with ZipFile(archive) as z:
            for vid, info in videos.items():
                with z.open(info['archive_member']) as src, (folder / vid).open('wb') as dst:
                    shutil.copyfileobj(src, dst)
    payload = json.dumps(list(pools.values()), separators=(',', ':')).replace('<', r'\u003c')
    template = Path(__file__).with_name('template.html').read_text()
    if not archive:
        template = template.replace('const lite=false', 'const lite=true')
    output.write_text(template.replace('DATA_HERE', payload))
    print(json.dumps(retrieval_metrics(list(groups.values())), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('data','rankings','output','archive'):
        parser.add_argument('--'+arg, type=Path, required=arg!='archive')
    build(**vars(parser.parse_args()))
