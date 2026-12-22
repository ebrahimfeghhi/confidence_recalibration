"""Run the official Protenix optimization kit against the frozen CUDA cohort."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess as sp
import time

import psutil
from prepare import digest


DISABLED_LEVERS = "blk2_block_path,blk2_chunked_k2b,k2b_flash_triattention"


def command(root, item, poses, mode, prediction_dir, backend):
    if backend == 'cuda':
        native = root.parent/'cuda-recycle-diffusion-timing'
        fold = root.parent.parent
        return [str(native/'backend/cf-af3'), str(native/'inputs'/item['input_id']/'features'),
                f'--bundle={fold}/cuda_weights/af3am-protenix2', '--family=protenix2', '--fast', '--memory=90',
                f'--seed={item["seed"]}', '--recycles=1', '--steps=20', f'--samples={poses}',
                '--poses-and-scores-only', f'--out={prediction_dir}/pose.cif']
    return [
        'bash', str(root/'upstream/protenix_v2/run.sh'), 'pred', '--mode', mode, '--det', '0',
        '--model_name', 'protenix-v2', '--input', item['job'], '--out_dir', str(prediction_dir),
        '--seeds', str(item['seed']), '--cycle', '2', '--step', '20', '--sample', str(poses),
        '--dtype', 'bf16', '--use_msa', 'true', '--use_template', 'false',
        '--use_default_params', 'false', '--use_tfg_guidance', 'false',
        '--need_atom_confidence', 'false',
    ]


def parse_log(log, item, mode):
    text = log.read_text(errors='replace')
    phase = [line for line in text.splitlines() if line.startswith(f"PHASE item={item['input_id']} ")]
    peak = [line for line in text.splitlines() if line.startswith(f"PEAK item={item['input_id']} ")]
    if len(phase) != 1 or len(peak) != 1:
        raise RuntimeError(f'Expected one synchronized timing and memory record in {log}.')
    fields = dict(re.findall(r'(\w+)=([^\s]+)', phase[0]))
    memory = dict(re.findall(r'(\w+)=([^\s]+)', peak[0]))
    assert fields['item'] == memory['item'] == item['input_id']
    assert int(fields['seed']) == item['seed']
    assert re.search(re.escape(item['input_id'])+r'[^\n]*\bN_token\s+'+str(item['actual_tokens'])+r'\b', text), 'Token count not verified.'
    assert re.search(r'\bACTIVE mode='+mode+r'\b', text), 'Optimization mode not active.'
    assert 'running the original Protenix instead' not in text, 'Official kit fell back.'
    assert all(lever in text for lever in DISABLED_LEVERS.split(',')), 'Required ablation not recorded.'
    assert f"PHASE-NOTE inconsistent timings for {item['input_id']}" not in text
    return {**{key: float(fields[key]) for key in ('trunk_s', 'sampler_s', 'conf_s', 'fwd_s', 'total_s')},
            **{key: float(memory[key]) for key in ('alloc_gib', 'reserved_gib')}}


def run_condition(root, items, poses, mode, backend, uuid, holder, verify, native_timing):
    pending = []
    for item in items:
        destination = root/'results'/backend/mode/item['input_id']/str(poses)
        destination.mkdir(parents=True, exist_ok=True)
        marker = destination/'complete.json'
        if marker.exists():
            previous = json.loads(marker.read_text())
            assert previous['manifest_sha256'] == digest(root/'manifest.json')
        else:
            pending.append(item)
    if not pending:
        return
    assert backend == 'anthropic' or len(pending) == 1
    item = pending[0]
    destination = root/'results'/backend/mode/item['input_id']/str(poses)
    # Retain failed-attempt logs and outputs without treating them as a successful result.
    attempt = destination/f'attempt-{time.time_ns()}'
    attempt.mkdir()
    predictions = attempt/'predictions'
    log = attempt/'run.log'
    capture = attempt/'capture'
    job = dict(item)
    if len(pending) > 1:
        assert len({row['seed'] for row in pending}) == 1
        batch = attempt/'batch.json'
        batch.write_text(json.dumps([json.loads(Path(row['job']).read_text())[0] for row in pending]))
        job['job'] = str(batch)
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('PROTENIX_OPT', 'MODEL_OPT_', 'PTX_')) or key in ('PYTHONPATH', 'PROTENIX_REMOTE_MSA', 'LAYERNORM_TYPE'):
            env.pop(key)
    env.update(PATH=str(root/'venv/bin')+':'+env['PATH'], CUDA_VISIBLE_DEVICES=uuid,
               PROTENIX_ROOT_DIR=str(root/'weights'), MODEL_OPT_JIT_ROOT=str(root/'jit'),
               MODEL_OPT_VERBOSE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MAX_JOBS='4', CUDA_HOME='/usr/local/cuda-13', TORCH_CUDA_ARCH_LIST='12.0',
               LAYERNORM_TYPE='torch', PYTHONUNBUFFERED='1')
    if backend == 'anthropic':
        env['MODEL_OPT_LEVERS_OFF'] = DISABLED_LEVERS
    if backend == 'cuda':
        predictions.mkdir()
        capture.mkdir()
        env['PROTENIX_BENCHMARK_DIR'] = str(capture)
        env['CUDA_CACHE_PATH'] = str(root/'native-cache')
        (root/'native-cache').mkdir(exist_ok=True)
    verify()
    native_timing.gpu_idle(uuid, holder)
    previous, resources = native_timing.safety(None)
    resource_samples = [resources]
    maximum = 0
    start = time.monotonic()
    with log.open('w') as stream:
        process = sp.Popen(command(root, job, poses, mode, predictions, backend), env=env,
                             cwd=root/'upstream/protenix_v2', stdout=stream, stderr=sp.STDOUT,
                             start_new_session=True)
        try:
            while process.poll() is None:
                verify()
                children = {process.pid}
                try:
                    processes = [psutil.Process(process.pid), *psutil.Process(process.pid).children(recursive=True)]
                    children.update(p.pid for p in processes)
                    for child in processes:
                        try:
                            if 'protenix_opt.unoptimized' in child.cmdline():
                                raise RuntimeError('Official kit fell back to stock Protenix.')
                        except psutil.NoSuchProcess:
                            pass
                except psutil.NoSuchProcess:
                    pass
                allowed = children | ({holder} if holder is not None else set())
                procs = native_timing.gpu_processes(uuid)
                if not set(procs) <= allowed and process.poll() is None:
                    # A child can be created between the process-tree and NVML snapshots.
                    children.update(p.pid for p in psutil.Process(process.pid).children(recursive=True))
                    if not set(procs) <= children | ({holder} if holder is not None else set()):
                        raise RuntimeError(f'Unexpected GPU processes: {set(procs)-allowed}')
                maximum = max(maximum, sum(v for p, v in procs.items() if p != holder))
                previous, resources = native_timing.safety(previous)
                resource_samples.append(resources)
                if time.monotonic()-start > 1800:
                    raise TimeoutError('One condition exceeded 30 minutes.')
                time.sleep(2)
            if process.returncode != 0:
                raise RuntimeError(f'Official Protenix exited {process.returncode}. See {log}')
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(15)
                except sp.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    elapsed = time.monotonic()-start
    for item in pending:
        if backend == 'cuda':
            timing = native_timing.parse_log(log.read_text(), 20, samples=poses)
            metrics = dict(timing)
            metrics.update(trunk_s=(timing['initial_trunk_ms']+timing['recycle_update_ms'])/1000,
                           sampler_s=timing['diffusion_ms']/1000, conf_s=timing['confidence_ms']/1000,
                           total_s=timing['native_total_with_capture_ms']/1000)
            pair, single = native_timing.pair_files(capture)
            metrics.update(pair_sha256=digest(pair), single_sha256=digest(single))
            shutil.rmtree(capture)
            for rank in range(poses):
                for suffix in ('.cif','_summary_confidences.json'):
                    assert (predictions/f'pose_sample{rank}{suffix}').stat().st_size > 0
        else:
            metrics = parse_log(log, item, mode)
            metrics['disabled_levers'] = DISABLED_LEVERS
            for rank in range(poses):
                for suffix in (f'_sample_{rank}.cif', f'_summary_confidence_sample_{rank}.json'):
                    matches = list(predictions.rglob(f"{item['input_id']}{suffix}"))
                    assert len(matches) == 1 and matches[0].stat().st_size > 0, f'Missing output {suffix}'
        sample_pattern = 'pose_sample*.cif' if backend == 'cuda' else f"{item['input_id']}_sample_*.cif"
        assert len(list(predictions.rglob(sample_pattern))) == poses
        metrics['compute_stage_sum_s'] = metrics['trunk_s']+metrics['sampler_s']+metrics['conf_s']
        metrics.update(input_id=item['input_id'], target_tokens=item['target_tokens'], actual_tokens=item['actual_tokens'],
                       steps=20, mode=mode, backend=backend, seed=item['seed'], poses=poses, cycles=2, gpu_uuid=uuid,
                       wall_seconds=elapsed if len(pending)==1 else None, group_wall_seconds=elapsed, group_size=len(pending),
                       peak_process_mib_sampled=maximum,
                       peak_account_ram_bytes=max(r['account_ram_bytes'] for r in resource_samples),
                       peak_account_cpu_cores=max(r['account_cpu_cores'] for r in resource_samples),
                       min_host_free_cores=min(r['host_free_cores'] for r in resource_samples),
                       manifest_sha256=digest(root/'manifest.json'), log=str(log))
        marker = root/'results'/backend/mode/item['input_id']/str(poses)/'complete.json'
        temporary = marker.with_suffix('.tmp')
        temporary.write_text(json.dumps(metrics, indent=2)+'\n')
        temporary.replace(marker)
        print(backend, item['target_tokens'], item['input_id'], poses, metrics['compute_stage_sum_s'], flush=True)


def run(args):
    root = args.root.resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    selected = [item for item in manifest['selected'] if args.replicate is None or item['replicate']==args.replicate]
    if args.input_id:
        selected = [item for item in selected if item['input_id']==args.input_id]
    assert selected, 'No matching inputs.'
    backends = ['cuda','anthropic'] if args.backend == 'both' else [args.backend]
    assert set(args.poses) <= set(manifest['pose_counts'])
    if args.dry_run:
        for item in selected:
            for poses in args.poses:
                for backend in backends:
                    print(command(root, item, poses, args.mode, Path('PREDICTION_DIR'), backend))
        return
    assert args.approved and args.gpu is not None, 'Explicit launch approval and a GPU are required.'
    verification = json.loads((root/'setup_verified.json').read_text())
    assert verification['manifest_sha256'] == digest(root/'manifest.json'), 'Input manifest changed after setup.'
    assert verification['upstream_commit'] == sp.check_output(['git','-C',str(root/'upstream'),'rev-parse','HEAD'], text=True).strip()
    assert digest(root/'weights/checkpoint/protenix-v2.pt') == manifest['official_checkpoint_sha256']
    native = root.parent/'cuda-recycle-diffusion-timing'
    assert digest(native/'manifest.json') == manifest['native_manifest_sha256']
    assert digest(native/'backend/cf-af3') == manifest['native_binary_sha256']
    assert digest(root.parent.parent/'cuda_weights/af3am-protenix2/protenix2.int8.bin.zst') == manifest['native_weights_sha256']
    spec = importlib.util.spec_from_file_location('native_timing', native/'run.py')
    native_timing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native_timing)
    uuid, name, capability = (p.strip() for p in native_timing.query(args.gpu,'uuid,name,compute_cap'))
    assert capability == '12.0' and 'RTX PRO 6000' in name
    for item in selected:
        assert digest(item['job']) == item['job_sha256']
        for path, checksum in item['msa_sha256'].items():
            assert digest(path) == checksum
        for filename, checksum in item['native_features_sha256'].items():
            assert digest(native/'inputs'/item['input_id']/'features'/filename) == checksum
    fold = root.parent.parent
    with native_timing.reserve_gpu(root, fold, uuid, args.holder_pid) as verify:
        # Reuse the official model across all inputs at one sample count. The native executable
        # retains its existing per-input launch and separate initial/recycle timers.
        for index, poses in enumerate(sorted(args.poses)):
            order = backends if (index+(args.replicate or 0))%2==0 else backends[::-1]
            for backend in order:
                groups = [selected] if backend=='anthropic' else [[item] for item in selected]
                for group in groups:
                    run_condition(root, group, poses, args.mode, backend, uuid, args.holder_pid, verify, native_timing)



if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(f'Interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--mode', choices=['fast','exact','big'], default='fast')
    parser.add_argument('--gpu')
    parser.add_argument('--holder-pid', type=int)
    parser.add_argument('--replicate', type=int, choices=[1,2,3])
    parser.add_argument('--input-id')
    parser.add_argument('--poses', type=int, choices=[5,10,15,20,25,30], nargs='+', default=[5,10,15,20,25,30])
    parser.add_argument('--backend', choices=['cuda','anthropic','both'], default='both')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--approved', action='store_true')
    args = parser.parse_args()
    run(args)
