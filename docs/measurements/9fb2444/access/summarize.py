"""Recompute CPU access medians from all alternating pairs."""
from pathlib import Path
import csv, statistics as st
root=Path(__file__).resolve().parent
rows=[]
for workers in (1,4):
 with (root/f'operations-{workers}.csv').open() as handle:
  samples=list(csv.DictReader(handle))
 assert len(samples)==120
 for kind,n in [('readback',65539), ('scattered',257), ('scattered',65539), ('fill',257), ('fill',65539)]:
  line=dict(workers=workers,operation=kind,items=n)
  for path,key in [('0','control'),('1','access')]:
   data=[s for s in samples if s['operation']==kind and int(s['items'])==n and s['path']==path]
   assert sorted(int(s['round']) for s in data)==list(range(12))
   line[key+'_ns_per_item']=st.median(int(s['ns'])/int(s['calls'])/n for s in data)
   line[key+'_allocations_per_call']=st.median(int(s['allocation_requests']) for s in data)
  line['time_ratio']=line['access_ns_per_item']/line['control_ns_per_item']
  rows.append(line)
with (root/'operations.csv').open('w') as handle:
 out=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
 out.writeheader()
 out.writerows(rows)
for r in rows:
 print('| {workers} | {operation} | {items:,} | {control_ns_per_item:.3f} | {access_ns_per_item:.3f} | {time_ratio:.3f} | {control_allocations_per_call:g} | {access_allocations_per_call:g} |'.format(**r))
