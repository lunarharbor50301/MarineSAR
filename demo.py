"""Build both dashboards from fictional examples without datasets or model weights."""
import json
from pathlib import Path
from local_repro.marinesar_comparison import render
from retrieval.rerank_hq import rank_pairs, FIELDS
from retrieval.dashboard import build

ROOT = Path('build/demo')
PROMPTS = ['A reef fish.', 'A fish swims around a rock.', 'A shallow reef in clear water.']


def save(name, obj):
    p = ROOT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = obj if p.suffix == '.jsonl' else [obj]
    p.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def mark(path):
    banner = '<p style="text-align:center">Synthetic example · No experimental results or video files</p>'
    path.write_text(path.read_text().replace('<main>', '<main>'+banner+'<script>window.demo=true</script>', 1))


def main():
    for split in ('short','long'):
        conditions = {}
        for i, field in enumerate(FIELDS):
            start = 50 if split=='long' and i==0 else 10+i
            conditions[field] = dict(query=PROMPTS[i], predicted_seconds=[start,start+10],
                                     iou=max(0,20-start)/start)
        case = dict(id=split+'/00001/0', reference_seconds=[[10,20]], is_main=True, conditions=conditions)
        save(f'{split}/summary.json', dict(total_events=1,total_videos=1))
        save(f'{split}/videos/{split}/00001.json',dict(video_key=split+'/00001',
             duration=30 if split=='short' else 90,cases=[case]))
    page = ROOT / 'selection.html'
    render(ROOT/'short', ROOT/'long', page)
    mark(page)
    ids = [f'video_{i:05d}.mp4' for i in range(1,11)]
    save('videos.jsonl',[dict(video_id=v,duration_seconds=60) for v in ids])
    queries = [dict(pool_id='query_00001',query_id='query_00001_'+f,field=f,
                    query=q,video_ids=ids) for f,q in zip(FIELDS,PROMPTS)]
    save('queries.jsonl',queries)
    rows = []
    for i,q in enumerate(queries):
        for j,v in enumerate(ids):
            rows.append(dict(pair_id=len(rows),query_id=q['query_id'],video_id=v,start_seconds=5,
                end_seconds=15,clip_end_seconds=15,supplied_gpt_score=.9 if i==j else .2,
                supplied_score_label=int(i==j)))
    rankings=rank_pairs(rows,{r['pair_id']:1-(r['pair_id']%10)/10 for r in rows})
    save('rankings-all.jsonl',[row for group in rankings.values() for row in group])
    build(ROOT, ROOT/'rankings-all.jsonl', ROOT/'retrieval.html')
    mark(ROOT/'retrieval.html')


if __name__=='__main__':
    main()
