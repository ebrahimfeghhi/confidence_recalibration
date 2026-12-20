"""Resumable raw Train feature cache, issue 34. CPU only."""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

import gemmi
import numpy as np
from scipy.spatial import cKDTree

F = Path.home() / 'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
BANK = F / 'training_ready/pose-to-pose-dockq-15seeds'
OUT = F / 'training_ready/issue34-full-features'
SNAPSHOT = Path.home() / 'bioemu2-issue24/cohort25-private/train15_scores.csv.gz'
TRAIN_HASH = '8c38c76ab323bc3e46ea012cca921a0b299fc2f524756f4e718e538d54a3fbe4'
SCHEMA = 'issue34-raw-v1'
SEEDS = np.repeat(np.arange(500000, 500015), 30)
SAMPLES = np.tile(np.arange(30), 15)
GRID = list(zip(SEEDS.tolist(), SAMPLES.tolist()))
SUPPORT_THRESHOLDS = (.23, .35, .49, .60, .70, .80, .90)
GEOM = [
    'initial_contacts_5A', 'interface_residues_5A',
    'contacts_10A', 'initial_interface_residues_10A',
    'clashes_2A', 'min_interchain_distance_A',
    'all_heavy_contacts_5A', 'all_heavy_interface_residues_5A',
    'all_heavy_contacts_10A', 'all_heavy_interface_residues_10A',
    'all_heavy_clashes_2A', 'all_heavy_min_interchain_distance_A',
]
AGR = ['all_agreement', 'all_valid_neighbors', 'within_seed_agreement',
       'within_seed_valid_neighbors', 'max_agreement', 'top10_mean_agreement',
       'top10_valid_neighbors', 'agreement_std', 'valid_neighbor_seeds',
       'valid_other_neighbor_seeds']
AGR += [f'{kind}_{int(t*100+0.1):02d}' for t in SUPPORT_THRESHOLDS
        for kind in ('support_seeds', 'support_other_seeds')]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def atomic_json(path, obj):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def release_cache(path):
    try:
        with path.open('rb') as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def validate_snapshot():
    with gzip.open(SNAPSHOT, 'rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == TRAIN_HASH
    digest = hashlib.sha256()
    with gzip.open(BANK/'scores_snapshot.csv.gz', 'rb') as f:
        digest.update(f.readline())
        rows = 0
        for line in f:
            if line.startswith(b'train,'):
                digest.update(line)
                rows += 1
    assert rows == 3365100 and digest.hexdigest() == TRAIN_HASH


def load_plan(entry):
    with gzip.open(BANK/'plans'/f'{entry["input_id"]}.json.gz', 'rt') as f:
        plan = json.load(f)
    digest = plan.pop('source_hash')
    assert digest == entry['source_hash'] == hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    plan['source_hash'] = digest
    assert plan['split'] == 'train' and [(p['seed'], p['sample']) for p in plan['poses']] == GRID
    assert len(plan['interfaces']) == entry['interfaces']
    return plan


def parse_pose(raw, requested):
    block = gemmi.cif.read_string(raw).sole_block()
    def col(name):
        return list(block.find_values('_atom_site.' + name))
    chains = np.asarray(col('auth_asym_id'))
    n = len(chains)
    residue = np.asarray(col('auth_seq_id'), dtype=np.int32)
    elements = np.asarray(col('type_symbol'))
    names = np.asarray(col('label_atom_id'))
    xyz = np.column_stack([np.asarray(col('Cartn_'+axis), dtype=np.float64) for axis in 'xyz'])
    assert n and len(residue) == len(elements) == len(names) == len(xyz) == n
    assert np.isfinite(xyz).all()
    for field, allowed in [('group_PDB', {'ATOM'}), ('pdbx_PDB_model_num', {'1'}),
                           ('label_alt_id', {'.', '?'}), ('pdbx_PDB_ins_code', {'.', '?'})]:
        values = col(field)
        assert len(values) == n and set(values) <= allowed, field
    assert not any(x in ('', '.', '?') for x in elements)
    heavy = ~np.isin(np.char.upper(elements), ['H', 'D', 'T'])
    out = {}
    for chain in requested:
        select = (chains == chain) & heavy
        assert select.any(), chain
        coords = xyz[select]
        _, ri = np.unique(residue[select], return_inverse=True)
        no_oxt = names[select] != 'OXT'
        # Match #33's native atom layout and float32 stored coordinate array.
        native_xyz = coords[no_oxt].astype(np.float32).astype(np.float64)
        out[chain] = ((native_xyz, ri[no_oxt], cKDTree(native_xyz)),
                      (coords, ri, cKDTree(coords)))
    return out


def geometry(a, b):
    xyz_a, res_a, tree_a = a
    _, res_b, tree_b = b
    sparse = tree_a.sparse_distance_matrix(tree_b, 10.0, output_type='ndarray')
    sparse = sparse[sparse['v'] < 10.0]
    if len(sparse):
        minimum = float(sparse['v'].min())
    else:
        minimum = float(tree_b.query(xyz_a, k=1, workers=1)[0].min())
    stride = int(res_b.max()) + 1
    def counts(contacts):
        ia = res_a[contacts['i']]
        ib = res_b[contacts['j']]
        return int(np.unique(ia.astype(np.int64)*stride+ib).size), int(np.unique(ia).size+np.unique(ib).size)
    c5, r5 = counts(sparse[sparse['v'] < 5.0])
    c10, r10 = counts(sparse)
    return c5, r5, c10, r10, int((sparse['v'] < 2.0).sum()), minimum


def agreement(matrix, undefined):
    matrix = np.asarray(matrix, dtype=np.float64)
    undefined = np.asarray(undefined, dtype=bool)
    assert matrix.shape == (450, 450) and undefined.shape == (450,)
    assert np.isfinite(matrix).all() and matrix.min() >= 0 and matrix.max() <= 1.000001
    assert np.all(matrix[undefined] == 0)
    valid = ~undefined[:, None] & ~undefined[None, :]
    np.fill_diagonal(valid, False)
    sim = (matrix + matrix.T) / 2.
    same_seed = SEEDS[:, None] == SEEDS[None, :]
    def reduce(mask):
        n = mask.sum(axis=1)
        means = np.full(450, np.nan)
        np.divide(np.where(mask, sim, 0.).sum(axis=1), n, out=means, where=n > 0)
        return means, n
    mean, n = reduce(valid)
    within, nw = reduce(valid & same_seed)
    assert (n <= 449).all() and (nw <= 29).all()
    vals = np.where(valid, sim, -np.inf)
    maximum = vals.max(axis=1)
    maximum[n == 0] = np.nan
    top = np.partition(vals, -10, axis=1)[:, -10:]
    topn = np.minimum(n, 10)
    topmean = np.full(450, np.nan)
    np.divide(np.where(np.isfinite(top), top, 0).sum(axis=1), topn, out=topmean, where=topn > 0)
    sd = np.full(450, np.nan)
    np.divide(np.where(valid, (sim-mean[:, None])**2, 0.).sum(axis=1), n, out=sd, where=n > 0)
    sd = np.sqrt(sd)
    seed_valid = valid.reshape(450, 15, 30).any(axis=2)
    other = SEEDS[:, None] != np.arange(500000, 500015)[None, :]
    features = [mean, n, within, nw, maximum, topmean, topn, sd,
                seed_valid.sum(axis=1), (seed_valid & other).sum(axis=1)]
    for threshold in SUPPORT_THRESHOLDS:
        support = (valid & (sim >= threshold)).reshape(450, 15, 30).any(axis=2)
        features.extend([support.sum(axis=1), (support & other).sum(axis=1)])
    return np.column_stack(features)


def output_valid(path, entry):
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as z:
        return (str(z['schema']) == SCHEMA and str(z['source_hash']) == entry['source_hash']
                and z['geometry'].shape == (entry['interfaces'], 450, len(GEOM))
                and z['agreement'].shape == (entry['interfaces'], 450, len(AGR))
                and np.isfinite(z['geometry']).all())


def extract(entry):
    started = time.monotonic()
    ident = entry['input_id']
    out = OUT/'shards'/f'{ident}.npz'
    if output_valid(out, entry):
        return dict(input_id=ident, status='reused', seconds=0)
    plan = load_plan(entry)
    interfaces = plan['interfaces']
    keys = np.array([i['key'] for i in interfaces])
    pairs = np.array([i['model_pairs'] for i in interfaces])
    native = np.asarray([i['native_dockq'] for i in interfaces], dtype=np.float64)
    iptm = np.asarray([i['shipped_iptm'] for i in interfaces], dtype=np.float64)
    assert pairs.shape == (len(keys), 450, 2) and (pairs[:, :, 0] != pairs[:, :, 1]).all()
    assert np.isfinite(native).all() and np.isfinite(iptm).all()
    mat = BANK/'train'/f'{ident}.npz'
    with np.load(mat, allow_pickle=False) as z:
        assert str(z['source_hash']) == plan['source_hash'] and str(z['input_id']) == ident
        assert np.array_equal(z['seed_ids'], SEEDS) and np.array_equal(z['sample_ids'], SAMPLES)
        assert np.array_equal(z['interfaces'], keys) and np.array_equal(z['model_chain_pairs'], pairs)
        assert np.allclose(z['native_dockq'], native, rtol=0, atol=5e-8)
        assert np.allclose(z['shipped_iptm'], iptm, rtol=0, atol=1e-12)
        checksums = json.loads(str(z['archive_sha256_json']))
        matrix_data = z['dockq']
        undefined = z['no_contact_reference']
        agr = np.stack([agreement(m, flag) for m, flag in zip(matrix_data, undefined, strict=True)])
        atom_policy = z['atom_policy']
    release_cache(mat)
    groups = defaultdict(dict)
    for j, pose in enumerate(plan['poses']):
        assert pose['member'] not in groups[pose['archive']]
        groups[pose['archive']][pose['member']] = j
    assert len(groups) == 15 and set(groups) == set(checksums)
    all_geometry = np.full((len(keys), 450, len(GEOM)), np.nan)
    for archive, members in groups.items():
        path = F/archive
        assert sha(path) == checksums[archive], archive
        seen = set()
        proc = subprocess.Popen(['zstd', '-qdc', '--', str(path)], stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=proc.stdout, mode='r|') as stream:
                for member in stream:
                    if member.name not in members:
                        continue
                    assert member.isfile() and member.name not in seen
                    seen.add(member.name)
                    j = members[member.name]
                    pp = [tuple(sorted(p)) for p in pairs[:, j].tolist()]
                    coords = parse_pose(stream.extractfile(member).read(), {c for p in pp for c in p})
                    computed = {p: geometry(coords[p[0]][0], coords[p[1]][0]) +
                                   geometry(coords[p[0]][1], coords[p[1]][1]) for p in set(pp)}
                    for i, pair in enumerate(pp):
                        all_geometry[i, j] = computed[pair]
            assert proc.wait(timeout=30) == 0 and seen == set(members), archive
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            release_cache(path)
    assert np.isfinite(all_geometry).all() and (all_geometry >= 0).all()
    assert (all_geometry[:, :, 0] <= all_geometry[:, :, 2]).all()
    assert (all_geometry[:, :, 1] <= all_geometry[:, :, 3]).all()
    confidence = np.stack([iptm.reshape(-1, 15, 30).mean(2).repeat(30, axis=1),
                           iptm.reshape(-1, 15, 30).std(2).repeat(30, axis=1)], axis=-1)
    tmp = out.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f, schema=SCHEMA, source_hash=plan['source_hash'], input_id=ident,
                            seed_ids=SEEDS, sample_ids=SAMPLES, interfaces=keys, model_chain_pairs=pairs,
                            native_dockq=native, shipped_iptm=iptm, geometry_names=GEOM, geometry=all_geometry,
                            agreement_names=AGR, agreement=agr, confidence=confidence, no_contact_reference=undefined,
                            atom_policy=atom_policy, archive_sha256_json=json.dumps(checksums, sort_keys=True))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(out)
    release_cache(out)
    return dict(input_id=ident, status='complete', seconds=time.monotonic()-started, interfaces=len(keys))


def resource(previous):
    account = Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
    service = Path('/sys/fs/cgroup') / Path(Path('/proc/self/cgroup').read_text().strip().split('::')[-1]).relative_to('/')
    now = time.monotonic()
    def cpu(path):
        return int((path/'cpu.stat').read_text().splitlines()[0].split()[1])
    a, s = cpu(account), cpu(service)
    host = np.asarray([int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]])
    ram = int((account/'memory.current').read_text())
    host_ram = next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    rates = (0., 0., 0.)
    if previous is not None:
        t, pa, ps, ph, old = previous
        if now-t >= 1.:
            dt = now-t
            d = host-ph
            rates = ((a-pa)/1e6/dt, (s-ps)/1e6/dt, (d.sum()-d[3]-d[4])/os.sysconf('SC_CLK_TCK')/dt)
        else:
            return previous, ram, host_ram, old
    return (now, a, s, host, rates), ram, host_ram, rates


def run(workers, pilot_only):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'shards').mkdir(exist_ok=True)
    validate_snapshot()
    index = json.loads((BANK/'plan_index.json').read_text())
    entries = sorted([e for e in index['inputs'] if e['split'] == 'train'], key=lambda e: (-e['tokens'], e['input_id']))
    assert len(entries) == 2135 and sum(e['interfaces'] for e in entries) == 6784
    pilot = json.loads((F/'training_ready/bioemu2-native-pilot33/manifest.json').read_text())
    pilot_ids = {e['input_id'] for e in pilot['inputs']}
    entries = sorted(entries, key=lambda e: (e['input_id'] not in pilot_ids, -e['tokens'], e['input_id']))
    if pilot_only:
        entries = [e for e in entries if e['input_id'] in pilot_ids]
    pending = [e for e in entries if not output_valid(OUT/'shards'/f'{e["input_id"]}.npz', e)]
    complete = len(entries)-len(pending)
    failed, active = [], {}
    start = time.monotonic()
    prev = None
    limit = min(16, workers)
    quota = 85
    print(f'{complete} verified shards, {len(pending)} remaining.', flush=True)
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        while pending or active:
            prev, ram, host_ram, (cores, job_cores, host_cores) = resource(prev)
            other_cores = max(cores-job_cores, 0.)
            other_host = max(host_cores-job_cores, 0.)
            # Margin protects folding CPU demand. Cap this service in the kernel.
            cap = min(85, int(95-other_cores), int(os.cpu_count()-55-other_host))
            if os.cpu_count()-host_cores < 50 or other_host+85 > os.cpu_count()-50:
                cap = min(cap, int(64-other_cores))
            cap = max(1, cap)
            if cap != quota:
                subprocess.run(['systemctl','--user','set-property','--runtime','sabdab2-issue34-features.service',
                                f'CPUQuota={cap*100}%'], check=True, stdout=subprocess.DEVNULL)
                quota = cap
            if ram >= 190e9 or host_ram < 200e9 or cores > 100:
                raise RuntimeError(f'Aggregate resource guard: RAM {ram}, host RAM {host_ram}, account CPU {cores}')
            if ram > 165e9 or os.cpu_count()-host_cores < 50:
                limit = max(1, min(limit-8, quota, 64))
            else:
                limit = min(workers, quota, limit+4)
            while pending and len(active) < limit and ram < 170e9 and cores < 95:
                e = pending.pop(0)
                active[pool.submit(extract, e)] = e
            if not active:
                time.sleep(2)
                continue
            done, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
            for future in done:
                e = active.pop(future)
                try:
                    result = future.result()
                    complete += 1
                except Exception as exc:
                    result = dict(input_id=e['input_id'], status='failed', error=repr(exc))
                    failed.append(result)
                    print(result, flush=True)
                with (OUT/'results.jsonl').open('a') as f:
                    f.write(json.dumps(result)+'\n')
            status = dict(completed=complete, total=len(entries), failed=len(failed), active=len(active),
                          workers=limit, elapsed_seconds=time.monotonic()-start,
                          account_ram_gb=ram/1e9, host_available_gb=host_ram/1e9,
                          account_cores=cores, job_cores=job_cores, host_cores=host_cores,
                          host_free_cores=os.cpu_count()-host_cores, service_quota_cores=quota)
            atomic_json(OUT/'progress.json', status)
            with (OUT/'resources.jsonl').open('a') as f:
                f.write(json.dumps(status)+'\n')
            if done and (complete//25 != (complete-len(done))//25 or not pending):
                print(json.dumps(status), flush=True)
    except BaseException:
        for proc in list(pool._processes.values()):
            proc.terminate()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    atomic_json(OUT/('pilot_summary.json' if pilot_only else 'extract_summary.json'),
                dict(completed=complete, total=len(entries), failures=failed, seconds=time.monotonic()-start,
                     schema=SCHEMA, snapshot_sha256=TRAIN_HASH))
    if failed:
        raise RuntimeError(f'{len(failed)} failed inputs; resume after fixing')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=80)
    p.add_argument('--pilot-only', action='store_true')
    args = p.parse_args()
    assert 1 <= args.workers <= 85
    run(args.workers, args.pilot_only)
