"""Write and optionally publish progress and milestones of one overnight run."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess as sp
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

REPO = "ebrahimfeghhi/confidence_recalibration"
ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def duration(seconds):
    return f"{seconds/3600:.1f} h" if seconds>=3600 else f"{seconds/60:.1f} min"


def snapshots(audits):
    log=audits/"resource-guard.jsonl"
    rows=[json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
    if not rows:
        return "Resource guard telemetry is unavailable."
    last=rows[-1]
    return (
        f"Account RAM recently {last['account_bytes']/1e9:.1f} GB, "
        f"peak {max(x['account_bytes'] for x in rows)/1e9:.1f} GB including file cache. "
        f"Account CPU recently {last['account_cores']:.1f} cores, "
        f"peak {max(x['account_cores'] for x in rows):.1f}. "
        f"Host available RAM {last['host_available_bytes']/1e9:.1f} GB."
    )


def pilot_report(audits):
    pilot=read(audits/"pilot32.json")
    smoke=read(audits/"smoke.json")
    work=audits.parent.parent
    checked=audits/"pilot-feature-audit.json"
    if not checked.exists():
        sp.run([str(work/".venv/bin/python"), str(ROOT/"feature_audit.py"), "--work", str(work)],
               env={**os.environ, "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},
               check=True,timeout=40)
    features=read(checked)
    medians=", ".join(f"{key}={value['quantiles'][1]:.3g}" for key,value in features["features"].items())
    workers=min(12,11_000_000_000//pilot["peak_worker_rss_bytes"])
    rate=pilot["new_bundles"]/pilot["seconds"]*60
    wall=(12495-pilot["verified"])/(rate*workers/4)*60
    return [
        "### Issue #22 pilot complete",
        f"Verified {pilot['verified']:,} bundles (4,800 poses) with four workers in "
        f"{duration(pilot['seconds'])}, including {smoke['verified']} reused smoke bundles. "
        f"Measured {rate:.1f} new bundles/min and {pilot['peak_worker_rss_bytes']/1e9:.2f} GB peak worker RSS.",
        f"With {workers} workers and ideal scaling, the remaining cache would take roughly "
        f"{duration(wall)}. The fixed pilot intentionally includes long and unusual inputs, "
        "so the production rate will give a better ETA.",
        f"Pilot cache payload {pilot['bytes']/1e6:.1f} MB. "
        f"{pilot['fallback']:,} poses used unchanged iPTM because chemistry was incomplete. "
        f"Stage CPU seconds (geometry/SASA/Rosetta/reduction): {', '.join(str(round(x)) for x in pilot['stages_seconds'])}.",
        f"Usable-pair feature medians: {medians}. "
        f"Coverage by size and antibody side, and feature quantiles: `{checked}`.",
    ]


def cache_report(audits):
    cache=read(audits/"cache-complete.json")
    full=read(audits/"full.json")
    return [
        "### Issue #22 cache and integrity audit completed",
        f"Verified {full['verified']:,} bundles and identical candidate anchors relative to issue #21. "
        f"Coverage is {cache['poses']['train']:,} Train and {cache['poses']['val']:,} Val poses.",
        f"Full-phase wall time {duration(full['seconds'])}. Numeric cache size {full['bytes']/1e9:.2f} GB. "
        f"{full['fallback']:,} poses retained unchanged iPTM because physical features were incomplete.",
        f"Shape-complementarity failures among otherwise usable pairs: {cache['sc_fails']:,} / "
        f"{cache['sc_contact_pairs']:,}. Extractor fingerprint `{cache['extractor_hash']}`.",
        ("The reranker is paused. Folding retains all its GPUs."
         if (audits.parent.parent/"pause-reranker").is_file()
         else "The guarded GPU handoff follows the Train-only preparation step."),
    ]


def fit_report(audits, work):
    group=work/"runs/fulltrain12"
    decision=read(group/"decision.json")
    best, final=decision["best_epoch"], decision["completed_epochs"]
    rows=[
        ("Val shipped", group/"epoch_00/val_metrics.json", "anchor"),
        (f"Val best e{best}", group/f"epoch_{best:02d}/val_metrics.json", "reranked"),
        (f"Val final e{final}", group/f"epoch_{final:02d}/val_metrics.json", "reranked"),
        ("Train 500 shipped", group/"best_train500/train500_metrics.json", "anchor"),
        (f"Train 500 e{best}", group/"best_train500/train500_metrics.json", "reranked"),
    ]
    lines=[
        "### Issue #22 fit completed",
        "| Cohort and checkpoint | Pool | Top-1 DockQ | >0.23 | >0.49 | Spearman | 95% paired DockQ change |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for label,path,arm in rows:
        report=read(path)
        for scope in ("pooled","within"):
            keys=[f"{scope}_{k}" for k in ("dockq","gt23","gt49","rho")]
            values=[f"{report[k][arm]:.4f}" if arm in report[k] else "—" for k in keys]
            interval="—" if arm=="anchor" else " to ".join(f"{x:+.4f}" for x in report[keys[0]]["ci95"])
            lines.append("| "+" | ".join([label,scope,*values,interval])+" |")
    events=[json.loads(line) for line in (audits/"gpu-events.jsonl").read_text().splitlines()]
    last=next(x for x in reversed(events) if x["action"]=="fit_complete")
    resume=next((x for x in reversed(events) if x["action"]=="fold_resumed"),None)
    lines += [
        f"Fit used physical GPU {last['gpu']}, batch {last['batch']}. "
        + (f"Restored folding worker PID {resume['pid']}."
           if resume else "The independent GPU recovery service owns any pending handback."),
        "The best-epoch interval is descriptive after checkpoint selection. "
        "Retain shipped iPTM if the corrected primary Val metric has no gain.",
        f"Checkpoints, raw outcomes and diagnostics: `{group}`.",
    ]
    return lines


def progress_report(audits, title="progress"):
    lines=[f"### Issue #22 {title}"]
    reranker_paused=(audits.parent.parent/"pause-reranker").is_file()
    last=None
    rates=[]
    for row in (audits/"overnight.log").read_text().splitlines():
        if match:=re.match(r"(smoke|pilot32|full): (\d+)/(\d+),",row):
            last=row
            if match[1]=="full":
                rates.append(int(match[2]))
    if (audits/"cache-complete.json").is_file():
        current=audits.parent.parent/"runs/fulltrain12/decision.json"
        if reranker_paused:
            lines.append("Cache audit passed. The reranker is paused.")
        elif current.is_file():
            decision=read(current)
            lines.append(f"Cache audit passed. Reranker checkpoints completed: "
                         f"{decision['completed_epochs']}/{decision.get('final_epoch',12)}.")
        else:
            lines.append("Cache audit passed. The runner is preparing the fit or waiting for a verified folding boundary.")
    elif (audits/"full.json").is_file():
        summary=read(audits/"full.json")
        lines.append(f"Extraction processed {summary['verified']:,}/{summary['total']:,} bundles. "
                     "The full cache audit is in progress.")
    else:
        lines.append(last or "See the live extraction log.")
        if len(rates)>40 and rates[-1]>rates[-41]:
            per_minute=(rates[-1]-rates[-41])/30
            minutes=max(0,12495-rates[-1])/per_minute
            eta=datetime.now(ZoneInfo("America/New_York"))+timedelta(minutes=minutes)
            lines.append(f"Recent extraction rate {per_minute:.1f} bundles/min. "
                         f"Estimated extraction finish {eta.strftime('%I:%M %p %Z')}, followed by the audit.")
        lines.append("The reranker is paused." if reranker_paused
                     else "The reranker fit is gated on the full cache audit.")
    failures=audits/"failed-shards.jsonl"
    count=len(failures.read_text().splitlines()) if failures.is_file() else 0
    lines.append(f"Logged failed shard attempts: {count}.")
    return lines


def publish(kind, lines, work, post):
    audits=work/"audits/preflight"
    report=audits/f"{kind}-report.md"
    rev=sp.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    now=datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M %Z")
    lines.extend([snapshots(audits),f"As of {now}. Logs: `{audits}`.",
                  f"[Code and reproduction commands](https://github.com/{REPO}/tree/{rev}/workflows/sabdab2/physics_rank)"])
    body="\n\n".join(lines[0:1])+"\n\n"
    for line in lines[1:]:
        body+=line+"\n" if line.startswith("|") else "\n"+line+"\n"
    tmp=report.with_suffix(".tmp")
    tmp.write_text(body)
    tmp.replace(report)
    if post:
        out=sp.check_output(["gh","api",f"repos/{REPO}/issues/22/comments","-X","POST",
                             "-F",f"body=@{report}","--jq",".html_url"],text=True,timeout=25).strip()
        (audits/f"{kind}-published.txt").write_text(out+"\n")
        print(out,flush=True)


def watch(args):
    audits=args.work/"audits/preflight"
    until=time.monotonic()+30*3600
    while time.monotonic()<until:
        elapsed=datetime.now(ZoneInfo("America/New_York"))
        active=sp.run(["systemctl","--user","is-active","--quiet",args.unit],timeout=12).returncode==0
        checks=[
            ("pilot",(audits/"pilot32.json").is_file(),lambda:pilot_report(audits)),
            ("cache",(audits/"cache-complete.json").is_file(),lambda:cache_report(audits)),
            ("fit", (audits/"gpu-events.jsonl").is_file()
             and '"action": "fit_complete"' in (audits/"gpu-events.jsonl").read_text(),
             lambda:fit_report(audits,args.work)),
            ("morning",active and not args.interval_minutes and 8<=elapsed.hour<11,
             lambda:progress_report(audits,"morning progress")),
        ]
        for name,ready,build in checks:
            if ready and not (audits/f"{name}-published.txt").exists():
                try:
                    publish(name,build(),args.work,args.post)
                except (OSError,ValueError,sp.SubprocessError) as error:
                    print(f"{name} report deferred: {error}",flush=True)
        if not active:
            fit_complete=checks[2][1]
            cache_only=(args.work/"pause-reranker").is_file() and checks[1][1]
            if not (fit_complete or cache_only) and not (audits/"stopped-published.txt").exists():
                log=(audits/"overnight.log").read_text().splitlines()[-14:]
                lines=["### Issue #22 pipeline stopped",
                       "The automated run ended before a complete fit report. "
                       "Verified shards and checkpoints are retained.", "\n".join(["```",*log,"```"])]
                publish("stopped",lines,args.work,args.post)
            return
        if args.interval_minutes:
            stamps=audits.glob("*-published.txt" if args.post else "*-report.md")
            last_report=max((stamp.stat().st_mtime for stamp in stamps),default=0)
            if time.time()-last_report>=args.interval_minutes*60:
                try:
                    publish("periodic",progress_report(audits),args.work,args.post)
                except (OSError,ValueError,sp.SubprocessError) as error:
                    print(f"Periodic report deferred: {error}",flush=True)
        time.sleep(60)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--unit",default="sabdab2-physics-rank-issue22.service")
    parser.add_argument("--post",action="store_true")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--interval-minutes",type=int,default=0,
                        help="publish a progress comment after this interval without a milestone")
    args=parser.parse_args()
    if args.interval_minutes<0:
        parser.error("--interval-minutes must be non-negative")
    if args.check:
        print(snapshots(args.work/"audits/preflight"))
    else:
        watch(args)
