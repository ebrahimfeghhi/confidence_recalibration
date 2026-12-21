"""Publish preflight, progress and final paired results for issue #43."""
from pathlib import Path
import json,sys,time,shutil,subprocess as sp
from fold43 import D,OUT
from report43 import summarize

ROOT=Path.home()/'issue43-extra-trunk-passes-review';REL=Path('workflows/sabdab2/issue43_extra_trunk_passes');DEST=ROOT/REL;BRANCH='experiment/issue43-extra-trunk-passes';LINK=f'https://github.com/ebrahimfeghhi/confidence_recalibration/tree/{BRANCH}/{REL}'


def active(unit):return sp.run(['systemctl','--user','is-active','--quiet',unit],timeout=15).returncode==0

def main():
    state_path=D/'run/handoff.json';s=json.loads(state_path.read_text()) if state_path.exists() else {};ng=len(list(OUT.glob('*/ready.json')));ns=len(list((D/'scores').glob('*/complete.json')))
    pilot=[]
    for pattern in ('*/prefix_verification.json','*/prefix_failed.json'):
        for p in (D/'pilot').glob(pattern):pilot.append(json.loads(p.read_text()))
    finished=(D/'generation_finished.json').exists() and (D/'run/resume_verified.json').exists() and not active('issue43-score.service')
    summary=dict(time=time.time(),status=s.get('status','preparing'),generation=ng,scored=ns,expected=188,pilot=pilot,bioemu_resumed=(D/'run/resume_verified.json').exists(),failure=s.get('failure'))
    (DEST/'progress.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Issue #43 progress',f'Status **{summary["status"]}**, {ng}/188 generated, {ns}/188 scored. BioEmu2 resumed: {summary["bioemu_resumed"]}.']
    if pilot:
        for p in pilot:lines.append(f'- Pilot {p["input_id"]}/{p["seed"]}: pair relative L2 {p["pair_relative_l2"]:.6g}; single {p["single_relative_l2"]:.6g}; passed {p["pass10_verified"]}.')
    if s.get('failure'):lines.append(f'- Failure: `{s["failure"]}`')
    if finished:
        result=summarize();shutil.copytree(result,DEST/'results',dirs_exist_ok=True)
        if (D/'score_finished.json').exists():shutil.copy2(D/'score_finished.json',DEST/'score_finished.json')
        shutil.copy2(D/'run/resume_verified.json',DEST/'resume_verified.json')
        coverage=json.loads((result/'coverage.json').read_text());lines.append(f'- Complete paired inputs: {coverage["complete_pairs"]}/94. Results, coverage, and paired bootstrap intervals are attached.')
        if (result/'summary.csv').exists():
            import csv
            rows=[r for r in csv.DictReader((result/'summary.csv').open()) if r['metric']=='agreement']
            for r in rows:lines.append(f'- {r["seed_group"]} agreement change {float(r["change"]):+.4f} (95% CI {float(r["ci_low"]):+.4f} to {float(r["ci_high"]):+.4f}).')
    lines.append(LINK);(DEST/'PROGRESS.md').write_text('\n'.join(lines)+'\n');sp.run(['git','add','--',str(REL)],cwd=ROOT,check=True)
    if sp.check_output(['git','status','--porcelain','--',str(REL)],cwd=ROOT,text=True).strip():
        sp.run(['git','commit','-m','Issue #43 '+('final results and BioEmu restoration' if finished else 'progress and prefix validation')],cwd=ROOT,check=True);sp.run(['git','push','origin',BRANCH],cwd=ROOT,check=True)
    sp.run(['gh','issue','comment','43','--body-file',str(DEST/'PROGRESS.md')],cwd=ROOT,check=True)
    if finished:
        sp.run(['systemctl','--user','stop','issue43-health.timer','issue43-watchdog.timer'],check=False)

if __name__=='__main__':main()
