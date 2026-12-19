"""Refresh official reports while the original in-memory supervisor finishes.

The old supervisor is left running and its raw trajectory files are untouched.
An explicit compatibility marker permits the old barrier reader to consume the
new independently scored pose records. Pre-correction JSONs are preserved.
"""
import hashlib
import json
from pathlib import Path
import shutil
from round_results import HERE,OUTPUT,METRIC,atomic,barrier_record,clean_pose,collect

ARCHIVE=OUTPUT/'pre_correction_records'
MARKER=OUTPUT/'legacy-supervisor-compat.json'


def preserve(path):
    rel=path.relative_to(OUTPUT);target=ARCHIVE/rel;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if path.read_bytes()==target.read_bytes():return
        digest=hashlib.sha256(path.read_bytes()).hexdigest()[:12];target=target.with_name(f'{target.stem}-{digest}{target.suffix}')
    if not target.exists():shutil.copy2(path,target)


def barrier_count():
    n=0
    for i in range(1,51):
        if not (OUTPUT/'rounds'/f'round-{i:02d}.json').exists():break
        n=i
    return n


def normalize_pose_records(final=False):
    for path in sorted((OUTPUT/'poses').glob('r*-*.json')):
        record=json.loads(path.read_text())
        # Raw measurements are preserved once, including the in-flight workers' records.
        legacy=any(set(record.get(k,{}))-{METRIC} for k in ('irmsd','irmsd_angstrom','mask_counts'))
        if legacy and not record.get('legacy_barrier_compatibility'):preserve(path)
        new=clean_pose(record) if final else barrier_record(record)
        if new!=record:atomic(path,new)


def refresh(final=False):
    if final:MARKER.unlink(missing_ok=True)
    normalize_pose_records(final)
    n=barrier_count()
    if not n:return 0
    manifest=json.loads((HERE/'cohort_manifest.json').read_text());manifest['rounds']=manifest['rounds'][:n]
    result=collect(manifest);assert result['completed_rounds']==n
    for entry in result['cumulative']:
        path=OUTPUT/'rounds'/f'round-{entry["completed_rounds"]:02d}.json';old=json.loads(path.read_text())
        if old.get('metric')!=METRIC:preserve(path)
        corrected={**old,**entry,'metric':METRIC,'mask_definition':result['mask_definition']}
        if corrected!=old:atomic(path,corrected)
    path=OUTPUT/'progress.json';old=json.loads(path.read_text()) if path.exists() else {}
    # The loaded supervisor may be between writing progress and its barrier.
    # Leave that in-flight barrier alone until the following refresh.
    if old.get('completed_rounds',0)>n:return n
    if path.exists() and old.get('metric')!=METRIC:preserve(path)
    summary={k:v for k,v in result.items() if k not in ('round_comparisons','cumulative','poses')}
    summary['total_rounds']=50
    summary.update({k:old[k] for k in ('elapsed_seconds','eta_seconds') if k in old})
    atomic(path,summary)
    path=OUTPUT/'cumulative.json'
    if path.exists() and old.get('metric')!=METRIC:preserve(path)
    atomic(path,result['cumulative'])
    return n

if __name__=='__main__':
    print(f'Corrected {refresh()} completed round barriers')
