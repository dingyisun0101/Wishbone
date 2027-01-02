"""Summarize every measured comparison from the two interleaved drivers."""
import collections,csv,gzip,json,statistics,sys
from pathlib import Path
def summarize(records,stream):
    groups=collections.defaultdict(dict)
    for row in records:
        _,case,size,backend,n,steps,reps,severity=row['arguments']
        assert size=='large' and len(row['samples'])==int(reps)==11
        key=case,backend,row['driver']
        assert row['block'] not in groups[key]
        groups[key][row['block']]=statistics.median(x['recurring_ns'] for x in row['samples'])/int(steps)/1000
    assert len(groups)==24 and all(set(blocks)==set(range(4)) for blocks in groups.values())
    w=csv.writer(stream,lineterminator='\n')
    w.writerow(['case','profile','driver','block_1_us','block_2_us','block_3_us','block_4_us','median_of_blocks_us'])
    for key,blocks in sorted(groups.items()):
        values=[blocks[i] for i in range(4)]
        w.writerow([*key,*(f'{v:.4f}' for v in values+[statistics.median(values)])])
if __name__=='__main__':
    with gzip.open(Path(__file__).with_name('paired.jsonl.gz'),'rt') as f:
        summarize(map(json.loads,f),sys.stdout)
