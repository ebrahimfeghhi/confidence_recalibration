"""Freeze a mixed early-completion order without changing the selected Train cohort."""
import json
import sqlite3

import numpy as np
from select41 import D,atomic,sha


def main():
    selection=D/'selection.json';data=json.loads(selection.read_text());started={}
    for db_path in (D/'results').glob('*/endpoints.sqlite'):
        with sqlite3.connect(f'file:{db_path}?mode=ro',uri=True) as db:
            count=db.execute('SELECT COUNT(*) FROM endpoints').fetchone()[0]
        if 0<count<1350:started[db_path.parent.name]=count
    rows=[]
    for g in data['groups']:
        misses={str(t):0 for t in (.23,.49)};possible={str(t):0 for t in (.23,.49)}
        for i in g['interfaces']:
            d=np.asarray(i['dockq']);q=np.asarray(i['iptm']);picked=d[np.argmax(q)]
            for t in (.23,.49):
                if d.max()>t:
                    possible[str(t)]+=1
                    misses[str(t)]+=int(picked<=t)
        kind='miss' if any(misses.values()) else ('success' if possible['0.23'] else 'no_acceptable')
        rows.append(dict(input_id=g['input_id'],tokens=g['tokens'],category=kind,missed_interfaces=misses,oracle_eligible_interfaces=possible,previously_committed=started.get(g['input_id'],0)))
    key=lambda r:(r['tokens'],r['input_id'])
    existing=sorted((r for r in rows if r['input_id'] in started),key=key)
    pools={k:sorted((r for r in rows if r['category']==k and r['input_id'] not in started),key=key) for k in ('miss','success','no_acceptable')}
    ordered=existing[:]
    for j in range(max(len(pools['miss']),len(pools['success']))):
        for kind in ('miss','success'):
            if j<len(pools[kind]):ordered.append(pools[kind][j])
    ordered.extend(pools['no_acceptable'])
    assert len(ordered)==len({r['input_id'] for r in ordered})==222
    for i,r in enumerate(ordered):r['queue_position']=i+1
    counts={k:sum(r['category']==k for r in rows) for k in pools}
    atomic(D/'priority_order.json',dict(selection_sha256=sha(selection),strategy='Finish partially saved inputs first; alternate miss and success inputs, shortest first within each category, then inputs with no acceptable pose; keep all 222 inputs and all original poses.',counts=counts,ordered=ordered));print(counts, 'already started',len(existing))


if __name__=='__main__':main()
