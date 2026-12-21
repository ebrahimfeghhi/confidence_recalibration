"""Thirty-minute progress check, GitHub status and final results publication."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import sqlite3
import subprocess as sp
import time
import sys
import shutil

from select41 import D,atomic
from prepare41 import quota_headroom
from report41 import main as report

ROOT=Path.home()/'issue41-bioemu2-cluster222-review'
REL=Path('workflows/sabdab2/issue41_bioemu2_cluster222')
DEST=ROOT/REL
BRANCH='experiment/issue41-bioemu2-cluster222'
LINK=f'https://github.com/ebrahimfeghhi/confidence_recalibration/tree/{BRANCH}/{REL}'
UNIT='issue41-bioemu2.service'


def read(path,default=None):return json.loads(path.read_text()) if path.exists() else default

def active(unit):
    return sp.run(['systemctl','--user','show',unit,'-p','ActiveState','--value'],capture_output=True,text=True).stdout.strip() in ('active','activating','deactivating')

def command(args):return sp.run(args,cwd=ROOT,check=True,text=True,capture_output=True)

def publish(message,body):
    command(['git','add','--',str(REL)])
    if command(['git','status','--porcelain','--',str(REL)]).stdout.strip():
        command(['git','commit','-m',message]);command(['git','push','-u','origin',BRANCH])
    path=D/'issue_progress.md';path.write_text(body);command(['gh','issue','comment','41','--body-file',str(path)])


def main():
    now=time.time();s=read(D/'run/handoff.json',{});m=read(D/'manifest.json');progress=[];count=0;wall=0.;failures=[]
    for path in (D/'results').glob('*/endpoints.sqlite'):
        with sqlite3.connect(f'file:{path}?mode=ro',uri=True,timeout=30) as db:
            try:n,t=db.execute('SELECT COUNT(*),SUM(wall_seconds) FROM endpoints').fetchone()
            except sqlite3.OperationalError:continue
        count+=n;wall+=t or 0.
    for path in (D/'results').glob('*/failures.jsonl'):failures.extend(path.read_text().splitlines())
    for path in (D/'run').glob('gpu*/progress.json'):progress.append(read(path))
    telemetry=D/'run/telemetry.jsonl';latest={}
    if telemetry.exists():
        with telemetry.open('rb') as f:
            f.seek(max(0,telemetry.stat().st_size-65536));lines=f.read().splitlines()
        for line in reversed(lines):
            try:latest=json.loads(line);break
            except json.JSONDecodeError:continue
    prior=read(D/'health_latest.json',{});elapsed=now-s.get('gpu_start',now);rate=count*3600/elapsed if elapsed>60 else 0
    if prior and count>=prior.get('count',0) and now-prior['time']>60:rate=(count-prior['count'])*3600/(now-prior['time'])
    isactive=active(UNIT);geom_active=active('issue41-geometry.service');completed=len(list((D/'results').glob('*/complete.json')));geom=read(D/'geometry_progress.json',{});stale=isactive and s.get('status')=='running' and now-latest.get('time',s.get('gpu_start',now))>900
    # Independent of the five-minute restoration watchdog. A verified stalled run cannot keep the GPUs indefinitely.
    if stale:
        sp.run([sys.executable,str(D/'run41.py'),'watchdog'],timeout=850,check=True)
        isactive=active(UNIT);s=read(D/'run/handoff.json',{})
    final=not isactive and not geom_active and s.get('verified_after_restore',False)
    status=dict(time=now,count=count,expected=299700,complete_inputs=completed,rate_per_hour=rate,estimated_hours_remaining=(299700-count)/rate if rate>0 else None,quota_headroom_bytes=quota_headroom(),telemetry=latest,worker_progress=progress,failures=failures,geometry=geom,state=s,active=isactive,geometry_active=geom_active)
    timestamp=datetime.fromtimestamp(now,ZoneInfo('America/New_York')).strftime('%Y-%m-%d %I:%M:%S %p EST')
    body=[f'## BioEmu2 Train experiment — {timestamp}',f'- Status: {s.get("status","preparing")}; **{count:,}/299,700** endpoints saved, {completed}/222 inputs complete.',f'- Quota headroom {status["quota_headroom_bytes"]/1e9:.1f} GB; additional endpoint storage projected {m["result_coordinate_bytes"]/1e9:.2f} GB in total.',f'- Geometry checks completed for {len(geom.get("complete_inputs",[]))} inputs; {len(geom.get("errors",{}))} geometry errors.',f'- GPU worker failures recorded: {len(failures)}; folding restored: {s.get("verified_after_restore",False)}.']
    if latest:
        body.append(f'- Account RAM {latest["account_ram_bytes"]/1e9:.1f} GB; CPU cores {latest["account_cores"]:.1f}; host available RAM {latest["host_available_bytes"]/1e9:.1f} GB; host free cores {latest["host_free_cores"]:.1f}.')
        body.append('- GPU utilization: '+', '.join(f'{card}: {v["utilization"]}% ({v["memory_mib"]} MiB)' for card,v in latest['gpus'].items())+'.')
    if not prior:body.append('- Initial runtime estimate 43–49 hours from previous campaign throughput. Actual throughput depends on input size; the three initially started large inputs finish first, then misses and successes alternate in increasing token order.')
    elif rate>0:body.append(f'- Latest measured rate {rate:,.0f} endpoints/hour; at that rate, {(299700-count)/rate:.1f} hours remaining (size-dependent; early short-input throughput can overestimate the final rate).')
    if final:
        report(DEST);coverage=read(DEST/'coverage.json');body.append(f'- Final coverage: {coverage["saved_endpoints"]:,} committed endpoints; {coverage["geometry_checked"]:,} geometry-checked; {coverage["geometry_flagged"]:,} flagged; {coverage["mean_defined"]:,} defined three-replica mean interface scores. Restoration checked with {s.get("restore_progress")}.')
        if count!=299700 or coverage['geometry_checked']!=count:body.append('- **Incomplete run:** inspect the retained logs and coverage table before using results.')
    body.append(f'\n[Reproducibility files and health report]({LINK}). Raw coordinate shards remain on Alderaan at `{D}/results`.')
    DEST.mkdir(parents=True,exist_ok=True);atomic(DEST/'health_latest.json',status);(DEST/'PROGRESS.md').write_text('\n'.join(body)+'\n');atomic(D/'health_latest.json',status)
    publish('Issue #41 '+('final coverage and feature tables' if final else 'BioEmu2 progress and resource health'), '\n'.join(body)+'\n')
    if final:
        atomic(D/'publication_complete.json',dict(time=now,count=count,coverage=coverage));sp.run(['systemctl','--user','stop','issue41-watchdog.timer','issue41-health.timer'],check=False)


if __name__=='__main__':main()
