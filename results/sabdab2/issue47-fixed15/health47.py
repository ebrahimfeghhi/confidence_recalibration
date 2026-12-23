"""Thirty-minute health update for #47: push a snapshot to the repo and refresh
the rolling issue comment. Read-only with respect to the experiment."""
import json, os, re, shutil, subprocess as sp, time
from pathlib import Path

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
A=F/'training_ready/issue46-adaptive'
D=F/'training_ready/issue47-fixed15'
REPO='ebrahimfeghhi/confidence_recalibration'
DEST=Path('results/sabdab2/issue47-fixed15/health')
PUB=Path.home()/'issue47-health-publication'
MARK='<!-- issue47-health -->'

def sh(*a,**k):
    return sp.run(a,text=True,capture_output=True,timeout=k.pop('timeout',120),**k)

def unit(name):
    r=sh('systemctl','--user','is-active',name)
    return r.stdout.strip() or 'unknown'

def count(p):
    return len(list(p.glob('*/complete.json'))) if p.is_dir() else 0

def read(p,default=None):
    try: return json.loads(p.read_text())
    except Exception: return default

def gpus():
    out=sh('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits').stdout
    rows=[l.split(', ') for l in out.splitlines() if l.strip()]
    want={}
    for idx in (3,4,7):
        u=sh('nvidia-smi','-i',str(idx),'--query-gpu=uuid,utilization.gpu,memory.used','--format=csv,noheader,nounits').stdout.strip()
        if not u: continue
        uuid,util,mem=[x.strip() for x in u.split(',')]
        want[idx]=dict(uuid=uuid,util_pct=int(util),mem_mb=int(mem),
                       pids=sorted(int(r[1]) for r in rows if r[0]==uuid))
    return want

def quota():
    out=sh('quota','-s').stdout.splitlines()
    for line in out:
        if '/dev/' in line:
            parts=line.split()
            return dict(used=parts[1],limit=parts[3])
    return {}

def snapshot():
    prog=read(D/'progress.json',{}) or {}
    sprog=read(D/'score_progress.json',{}) or {}
    cg=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
    ram=int((cg/'memory.current').read_text())/1024**3 if (cg/'memory.current').exists() else None
    bundles=count(D/'final')
    pilots=count(D/'pilot')
    scored=count(D/'scores')
    started=read(D/'switch47.json',{}) or {}
    used=sum(f.stat().st_size for f in (D/'final').glob('*/*') ) if (D/'final').is_dir() else 0
    snap=dict(time=time.time(),
              eastern=sh('date','+%-I:%M %p ET, %b %-d',env=dict(os.environ,TZ='America/New_York')).stdout.strip(),
              services=dict({n:unit(n) for n in ('issue47-switch.service','issue47-fixed15.service',
                                                 'issue46-adaptive.service','issue41-bioemu2.service',
                                                 'issue44-short-diffusion.service')}),
              switch_phase=started.get('phase'),
              pilots_complete=pilots, pilot_verified=(D/'pilot_verified.json').is_file(),
              bundles_committed=bundles, bundles_target=12490,
              seeds_scored=scored,
              round_in_progress=prog.get('round'), progress_time=prog.get('time'),
              score_failures=sprog.get('failed') or {},
              issue46_committed=count(A/'final'), issue46_target=12490,
              account_ram_gib=round(ram,1) if ram else None,
              final_bytes=used, quota=quota(), gpus=gpus(),
              resources=prog.get('resources'))
    return snap

def throughput(snap):
    """Seeds per hour from the oldest and newest committed bundle marker."""
    marks=sorted((D/'final').glob('*/complete.json'),key=lambda p:p.stat().st_mtime) if (D/'final').is_dir() else []
    if len(marks)<2: return None
    span=marks[-1].stat().st_mtime-marks[0].stat().st_mtime
    if span<=0: return None
    return (len(marks)-1)/span*3600

def body(snap,rate):
    g=snap['gpus']
    lines=[MARK,f"### #47 health — {snap['eastern']}","",
           f"- **Services**: "+", ".join(f"`{k.replace('.service','')}`={v}" for k,v in snap['services'].items()),
           f"- **Switch phase**: {snap['switch_phase']}",
           f"- **Pilots**: {snap['pilots_complete']}/3 complete, verified={snap['pilot_verified']}",
           f"- **Production**: {snap['bundles_committed']:,}/12,490 bundles committed, {snap['seeds_scored']:,} seeds natively scored, round {snap['round_in_progress']}",
           f"- **#46 preserved**: {snap['issue46_committed']:,}/12,490 committed bundles"]
    if rate:
        left=12490-snap['bundles_committed']
        lines.append(f"- **Throughput**: {rate:.0f} seeds/h; round 1 (1,520) and full run ETA below")
        lines.append(f"- **ETA**: full run {left/rate:.1f} h remaining at the current rate")
    lines.append(f"- **GPUs**: "+"; ".join(f"card {k} {v['util_pct']}% {v['mem_mb']}MiB pids={v['pids']}" for k,v in g.items()))
    lines.append(f"- **Resources**: account RAM {snap['account_ram_gib']} GiB / 200 GB cap; quota {snap['quota'].get('used')} of {snap['quota'].get('limit')}; #47 final/ holds {snap['final_bytes']/1e9:.2f} GB")
    if snap['score_failures']:
        lines.append(f"- **SCORING FAILURES**: {snap['score_failures']}")
    return "\n".join(lines)+"\n"

def publish(snap,rate):
    REPO_ROOT=Path.home()/'confidence_recalibration'
    if not (PUB/'.git').exists():
        sh('git','-C',str(REPO_ROOT),'fetch','origin','main',timeout=600)
        sh('git','-C',str(REPO_ROOT),'worktree','add','--detach',str(PUB),'origin/main',timeout=600)
    def git(*a,**k): return sh('git','-C',str(PUB),*a,**k)
    git('fetch','origin','main',timeout=600); git('checkout','--detach','origin/main',timeout=600)
    path=PUB/DEST; path.mkdir(parents=True,exist_ok=True)
    (path/'latest.json').write_text(json.dumps(snap,indent=2,default=str)+'\n')
    history=path/'history.jsonl'
    with history.open('a') as f: f.write(json.dumps(snap,default=str)+'\n')
    (path/'README.md').write_text(body(snap,rate).replace(MARK,'').lstrip()+
        "\nAutomatic thirty-minute snapshot written by `health47.py`. `history.jsonl` appends every sample.\n")
    git('add','-f',str(DEST),timeout=120)
    if git('diff','--cached','--quiet').returncode:
        git('-c','user.name=ebrahimfeghhi','-c',f'user.email={os.environ.get("GIT_EMAIL","noreply@anthropic.com")}',
            'commit','-m',f'#47 health snapshot {snap["eastern"]}',timeout=120)
        push=git('push','origin','HEAD:main',timeout=600)
        if push.returncode:
            git('fetch','origin','main',timeout=600);git('rebase','origin/main',timeout=300)
            git('push','origin','HEAD:main',timeout=600)
    return git('rev-parse','HEAD').stdout.strip()

def comment(text):
    found=sh('gh','api','--paginate',f'repos/{REPO}/issues/47/comments','--jq',
             f'.[] | select(.body | startswith("{MARK}")) | .id').stdout.split()
    if found:
        sh('gh','api','-X','PATCH',f'repos/{REPO}/issues/comments/{found[-1]}','-f',f'body={text}')
    else:
        sh('gh','issue','comment','47','--repo',REPO,'--body',text)

def main():
    snap=snapshot(); rate=throughput(snap)
    commit=publish(snap,rate)
    text=body(snap,rate)+f"\nSnapshot commit `{commit[:10]}` · [health directory](https://github.com/{REPO}/tree/main/{DEST})\n"
    comment(text)
    print(json.dumps(snap,indent=2,default=str))

if __name__=='__main__': main()
