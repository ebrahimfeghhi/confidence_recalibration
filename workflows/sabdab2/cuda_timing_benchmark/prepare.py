"""CPU-only preparation of a reproducible Protenix CUDA timing benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

TARGETS = (250, 500, 750, 1000, 1250, 1500)
REPLICATES = 3
SEED = 500000


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def atomic(p, value):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def select(inventory):
    chosen = []
    used = set()
    for target in TARGETS:
        candidates = sorted(
            (k for k,v in inventory['inputs'].items()
             if k not in used and inventory['split_by_input'][k]=='train'
             and v['standard_residues']),
            key=lambda k: (abs(inventory['inputs'][k]['tokens']-target), k))
        assert len(candidates) >= REPLICATES
        for i, ident in enumerate(candidates[:REPLICATES]):
            v=inventory['inputs'][ident]
            chosen.append(dict(input_id=ident,target_tokens=target,actual_tokens=v['tokens'],replicate=i+1,seed=SEED,job=v['job']))
            used.add(ident)
    assert len(chosen)==len(used)==18
    return chosen


def instrument(source, dest):
    """Read-only timing and final-state capture in a separate source tree."""
    if dest.exists():
        raise FileExistsError(f'Existing benchmark backend {dest}; use a fresh setup directory.')
    shutil.copytree(source,dest,symlinks=True)
    path=dest/'af3/src/af3.cu'
    text=path.read_text()
    anchor='''    auto afterPass = [&](int pass) {
      if (!tapContacts) return;'''
    patch='''    const char* benchmarkDir = std::getenv("PROTENIX_BENCHMARK_DIR");
    std::chrono::steady_clock::time_point benchmarkPassStart;
    auto afterPass = [&](int pass) {
      if (benchmarkDir) {
        CK(cudaDeviceSynchronize());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - benchmarkPassStart).count();
        printf("BENCHMARK_PASS %d wall_ms %.6f\\n", pass+1, ms);
        fflush(stdout);
        if (pass == lastPass) {
          const size_t pc = (size_t)t.n*t.n*t.C;
          const size_t sc = (size_t)t.n*t.Cs;
          const size_t bytes = pc*(t.p16 ? 2 : 4);
          std::vector<unsigned char> pairHost(bytes);
          CK(cudaMemcpy(pairHost.data(), t.pair, bytes, cudaMemcpyDeviceToHost));
          writeWhole(std::string(benchmarkDir) + (t.p16 ? "/pair.bf16" : "/pair.f32"), pairHost.data(), bytes);
          std::vector<float> singleHost(sc);
          CK(cudaMemcpy(singleHost.data(), t.single, sc*sizeof(float), cudaMemcpyDeviceToHost));
          writeWhole(std::string(benchmarkDir) + "/single.f32", singleHost.data(), sc*sizeof(float));
        }
      }
      if (!tapContacts) return;'''
    loop='    for (int pass = 0; pass <= lastPass; ++pass) {'
    assert text.count(anchor)==text.count(loop)==1, 'Backend source no longer matches the audited timing hook.'
    text=text.replace(anchor,patch).replace(loop,loop+'''
      if (benchmarkDir) {
        CK(cudaDeviceSynchronize());
        benchmarkPassStart = std::chrono::steady_clock::now();
      }''')
    path.write_text('#include <chrono>\n#include <cstdlib>\n'+text)
    return digest(path)


def prepare(fold, out, resume=False):
    if (out/'manifest.json').exists():
        raise FileExistsError('Benchmark already prepared; preserve the frozen manifest.')
    out.mkdir(parents=True,exist_ok=True)
    home=Path.home();inventory_path=fold/'train_pose15/inventory_train_val.json';inv=json.loads(inventory_path.read_text());selected=select(inv)
    frozen=dict(inventory_sha256=digest(inventory_path),selection=selected)
    if resume:
        assert json.loads((out/'selection.json').read_text())==frozen
    else:
        atomic(out/'selection.json',frozen)
    src=fold/'train_pose15/backend';backend=out/'backend';source_hash=digest(src/'af3/src/af3.cu')
    if resume:
        assert 'BENCHMARK_PASS' in (backend/'af3/src/af3.cu').read_text()
        patched_hash=digest(backend/'af3/src/af3.cu')
    else:
        patched_hash=instrument(src,backend)
    cuda=Path('/usr/local/cuda/bin');env=dict(os.environ,PATH=f'{cuda}:{os.environ["PATH"]}',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    binary=backend/'cf-af3'
    if not (resume and binary.is_file() and digest(binary)!=digest(src/'cf-af3') and 'built ./cf-af3' in (out/'build.log').read_text()):
        with (out/'build.log').open('w') as f:
            sp.run(['bash',str(backend/'build.sh'),'af3','--archs=120'],env=env,stdout=f,stderr=sp.STDOUT,check=True)
    assert binary.is_file() and digest(binary)!=digest(src/'cf-af3')
    # Prepare the actual features once on CPU. The timed runs will reuse these exact files.
    sys.path[:0]=[str(fold),str(home/'Protenix')]
    os.environ.update(PROTENIX_ROOT_DIR=str(home),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    from cuda_training_cache import prepare as prepare_features
    (out/'inputs').mkdir(exist_ok=True);weights=fold/'cuda_weights/af3am-protenix2';ccd=home/'common/components.cif'
    for item in selected:
        ident=item['input_id'];path=out/'inputs'/ident
        original=fold/'train_generation/cache'/f'{ident}-s{SEED}'/'trunk.json'
        meta=json.loads(original.read_text())
        # Older receipts omit this optional field; the original generation adapter
        # uses the CUDA trainer featuriser as its default for standard residues.
        featuriser=Path(meta.get('featuriser',fold/'colabfold-cuda-trainer/cpp/featurise/af3-featurise'))
        job=Path(item['job']);assert featuriser.exists() and job.exists()
        if resume and (path/'input_report.json').exists():
            assert all((path/'features'/n).is_file() for n in ('model.bin','model.idx'))
            feature_prep_seconds=None
        else:
            started=time.monotonic()
            prepare_features(job,path,featuriser,ccd,SEED)
            feature_prep_seconds=time.monotonic()-started
        report=json.loads((path/'input_report.json').read_text());assert report['tokens']==item['actual_tokens']
        item.update(input_report=report,feature_prep_seconds=feature_prep_seconds,job_sha256=digest(job),featuriser_sha256=digest(featuriser),features_sha256={n:digest(path/'features'/n) for n in ('model.bin','model.idx')})
        print(item['target_tokens'],item['actual_tokens'],ident,report['msa_rows'],flush=True)
    manifest=dict(schema=1,targets=TARGETS,seed=SEED,samples=30,passes=2,recycles=1,denoising_steps=[20,200],feature_source='original SAbDab2 CUDA generation path, no quality selection',inventory_sha256=digest(inventory_path),source_af3_sha256=source_hash,instrumented_af3_sha256=patched_hash,binary_sha256=digest(binary),original_binary_sha256=digest(src/'cf-af3'),weights_sha256=digest(weights/'protenix2.int8.bin.zst'),selected=selected)
    atomic(out/'manifest.json',manifest);(out/'manifest.sha256').write_text(digest(out/'manifest.json')+'\n')
    print('CPU setup complete. No GPU inference was launched.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('fold_root',type=Path);p.add_argument('output',type=Path);p.add_argument('--resume',action='store_true');a=p.parse_args();prepare(a.fold_root.resolve(),a.output.resolve(),resume=a.resume)
