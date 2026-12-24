"""Recompute aggregate results from local predictions without loading either model."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from local_repro.marinesar_comparison import evaluation_data
from retrieval.rerank_hq import FIELDS, read_jsonl, retrieval_metrics


def localization(directory, split):
    videos = evaluation_data(directory, split)
    cases = [c for v in videos for c in v['cases']]
    fields = {}
    for field in FIELDS:
        scores = [c['conditions'][field]['iou'] for c in cases]
        fields[field] = dict(mean_iou=mean(scores), hit_at_iou_05=mean(x >= .5 for x in scores))
    return dict(videos=len(videos), paired_events=len(cases), fields=fields)


def retrieval(path):
    groups = defaultdict(list)
    for row in read_jsonl(path):
        groups[row['query_id']].append(row)
    ranks = [sorted(rows, key=lambda r:r['rank']) for rows in groups.values()]
    def stats(rows):
        values = retrieval_metrics(rows)
        return {k:v for k,v in values.items() if k.startswith(('queries','reference','mrr','hit_at','recall_at_1','recall_at_5'))}
    return dict(scored_pairs=sum(map(len,ranks)), overall=stats(ranks),
                fields={f:stats([r for r in ranks if r[0]['field']==f]) for f in FIELDS})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('short','long','rankings'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(dict(short=localization(args.short,'short'),
                          long=localization(args.long,'long'),
                          retrieval=retrieval(args.rankings)), indent=2))
