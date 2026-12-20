"""Safely prioritize ten sequential 5 us trajectories per original pose."""
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import defaultdict

D = Path.home() / 'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue40-adaptive-bioemu2'
RUN = D / 'run'
TASKS = RUN / 'seq-tasks.json'
ORIGINAL = RUN / 'seq-tasks-original.json'
PRIORITY = RUN / 'seq-tasks-priority5000.json'
STATE = D / 'priority_override.json'
MARKERS = RUN / 'task_done/seq'
UNIT = 'issue40-adaptive-bioemu2.service'


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(tmp, path)


def averaged_direct():
    values = defaultdict(list)
    with gzip.open(D / 'direct_report/direct_lag_per_replica.csv.gz', 'rt') as source:
        for row in csv.DictReader(source):
            values[int(row['lag_ns']), row['pair_id'], row['group']].append(
                (int(row['replica']), float(row['acceptable_irmsd']), float(row['incorrect_irmsd'])))
    results = []
    for lag in sorted({key[0] for key in values}):
        counts = {g: {'wins': 0, 'n': 0, 'ties': 0} for g in ('rescue', 'retention')}
        for (duration, _, group), rows in values.items():
            if duration != lag:
                continue
            assert sorted(row[0] for row in rows) == list(range(10))
            delta = sum(row[2] - row[1] for row in rows) / 10
            counts[group]['n'] += 1
            counts[group]['wins'] += int(delta > 1e-6)
            counts[group]['ties'] += int(abs(delta) <= 1e-6)
        assert [counts[g]['n'] for g in counts] == [49, 47]
        accuracy = sum(c['wins'] / c['n'] for c in counts.values()) / 2
        results.append(dict(lag_ns=lag, counts=counts, balanced_accuracy=accuracy))
    return results


def install():
    with (RUN / 'seq-claims.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if STATE.exists():
            print(json.dumps(read(STATE)))
            return
        original = read(TASKS)
        assert len(original) == 288 and all(t['lags'] == [70, 10, 250] for t in original)
        pairs = [t['pair_id'] for t in original if t['replica'] == 0]
        assert len(pairs) == len(set(pairs)) == 96
        priority = [dict(task=f'priority5000-{p}-r{r}', pair_id=p, replica=r, lags=[5000])
                    for r in range(10) for p in pairs]
        # Validate deterministic RNG seeds for the entire combined design.
        seeds = set()
        for mode, lags, n in [('direct', [10, 70, 250, 500, 1000, 5000], 10),
                              ('seq', [70, 10, 250], 3), ('seq', [5000], 10)]:
            for p in pairs:
                for lag in lags:
                    for r in range(n):
                        for label in ('acceptable', 'incorrect'):
                            key = f'issue40-v1|{p}|{mode}|{lag}|{r}|{label}'.encode()
                            seed = hashlib.sha256(key).digest()[:6]
                            assert seed not in seeds
                            seeds.add(seed)
        assert not ORIGINAL.exists() and not PRIORITY.exists()
        write(ORIGINAL, original)
        write(PRIORITY, priority)
        scores = averaged_direct()
        now = time.time()
        deadline = read(D / 'deadline.json')
        state = dict(updated_at=now, source='https://github.com/ebrahimfeghhi/confidence_recalibration/issues/40#issuecomment-7892039685',
                     user_instruction='Ten independent trajectories per pose at the longest condition first',
                     original_selected_ns=[70, 10, 250], priority_ns=5000, priority_replicas_per_pose=10,
                     steps_per_trajectory=20, step_ns=250, pairs=96, priority_steps=38400,
                     direct_averaged_irmsd=scores, unique_rng_seeds=len(seeds),
                     dispatch_deadline=deadline['dispatch_deadline'], hard_deadline=deadline['deadline'],
                     original_tasks_sha256=hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
                     priority_tasks_sha256=hashlib.sha256(PRIORITY.read_bytes()).hexdigest(),
                     original_claimed_at_switch=len(read(RUN / 'seq-claims.json')),
                     original_done_at_switch=len(list(MARKERS.glob('*.json'))))
        write(STATE, state)
        write(TASKS, priority)
        print(json.dumps(state))


def active():
    state = subprocess.run(['systemctl', '--user', 'show', UNIT, '-p', 'ActiveState', '--value'], capture_output=True, text=True, check=True).stdout.strip()
    return state in ('active', 'activating', 'deactivating')


def generate_report(n, folder):
    dest = D / 'priority_report' / folder
    if (dest / 'summary.json').exists():
        return True
    result = subprocess.run([sys.executable, str(D / 'priority_report40.py'), str(n), str(dest)])
    if result.returncode:
        print(f'Report {folder} failed with {result.returncode}; retrying', flush=True)
    return result.returncode == 0


def monitor():
    priority = read(PRIORITY)
    original = read(ORIGINAL)
    wanted = {t['task'] for t in priority}
    subsets = {n: {t['task'] for t in priority if t['replica'] < n} for n in range(1, 11)}
    while True:
        running = active()
        claims = read(RUN / 'seq-claims.json')
        done = {p.stem for p in MARKERS.glob('*.json')}
        if running and wanted <= claims.keys():
            with (RUN / 'seq-claims.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                tasks = read(TASKS)
                if len(tasks) == len(priority):
                    write(TASKS, priority + original)
                    write(D / 'priority_handoff.json', dict(time=time.time(), priority_claimed=len(wanted), priority_done=len(wanted & done)))
        reports_complete = True
        for n in (3, 10):
            if subsets[n] <= done:
                reports_complete &= generate_report(n, f'replicas{n:02d}')
        if not running:
            n_complete = max((n for n, ids in subsets.items() if ids <= done), default=0)
            if n_complete and n_complete not in (3, 10):
                reports_complete &= generate_report(n_complete, f'replicas{n_complete:02d}')
            if n_complete < 10:
                reports_complete &= generate_report(10, 'final_coverage')
            if reports_complete:
                break
        time.sleep(2 if reports_complete else 30)


if __name__ == '__main__':
    {'install': install, 'monitor': monitor}[sys.argv[1]]()
