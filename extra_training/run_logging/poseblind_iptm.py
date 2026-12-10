#!/usr/bin/env python
"""ipTM FROM THE CONFIDENCE HEAD WITH THE POSE REMOVED, one number per (unit, interface).

THE POINT. Every ipTM we hold is a function of a pose. This asks what the head says with the pose
pathway cut, so the pose-dependent part of a score can be separated from the part the trunk alone
already determines. It is the pose-agnostic control the within-seed ranking work has never had.

HOW THE POSE IS REMOVED. ConfidenceHead.memory_efficient_forward touches the pose in exactly one
place -- protenix/model/modules/confidence.py:281-307, where

    distance_pred = torch.cdist(x_pred_rep_coords, x_pred_rep_coords)

is added into z_pair through TWO linears and nothing else:

    z_pair = z_pair + self.linear_no_bias_d(one_hot(distance_pred, lower_bins, upper_bins))
    z_pair = z_pair + self.linear_no_bias_d_wo_onehot(distance_pred.unsqueeze(-1))

Everything downstream -- the 4 pairformer blocks, the PAE head, ipTM -- sees the pose only through
those two terms. So this zeros `linear_no_bias_d.weight` and `linear_no_bias_d_wo_onehot.weight`
rather than reimplementing the forward: the pose's only pathway is multiplied by zero, which is
both exact and impossible to get subtly wrong. --verify-blind proves it by scoring two DIFFERENT
poses of the same unit and requiring bitwise-identical PAE logits.

WHY ONE FORWARD PER UNIT AND NOT PER POSE -- AND WHY A UNIT IS (pdb, seed), NOT A STRUCTURE. With
the pose pathway cut the output no longer depends on x at all, so all 15 poses of a (pdb, seed)
share one answer: 9,799 forwards over the SAbDab set instead of 146,985, which is why this is hours
rather than a week. It does NOT collapse further to one per structure, because z_trunk is what the
head reads and there is a separate trunk per seed -- training/fold/trunks/9cct/free_500009.npz is
not free_500003.npz, and the whole reason ipTM varies across seeds is that those differ. 856
structures, 9,799 units. x is still passed because the signature needs it, as zeros of the right
shape -- no pose npz is read anywhere here.

WHAT LIMITS IT IS THE TRUNK READ, NOT THE GPU. The trunks are stored UNCOMPRESSED (zip method 0),
mean 222 MiB per unit, 2.07 TiB over the set, and phase_j_rescore_cache.load_unit is a disk read
followed by a synchronous pageable host-to-device copy of the same bytes. Run serially the GPU
waits on the disk for most of the pass. So the read is moved off the main thread: --workers threads
run read_unit_host, which touches no CUDA and is safe off-thread by construction, and the main
thread does unit_from_host and the forward. Lookahead is bounded, because each queued unit holds
its whole ~222 MiB dict on the host.

RESUMABLE. A row is (pdb, iface, seed); a rerun reads --out and skips the units already in it.
"""
import argparse
import collections
import csv
import glob
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, "/home/ebrahim/Protenix")

# THE OWNER'S CEILING, ENFORCED HERE RATHER THAN REMEMBERED. The budget on 2026-11-29 is 90 cores
# for THIS PLUS DeepRank combined, and 250 GB of RAM while MemAvailable stays above 500 GB, so the
# number here is a per-process cap and not a licence to take 90: check what is already running
# before choosing --workers. The readers are disk-bound anyway -- the trunks are stored
# UNCOMPRESSED, so a reader thread is waiting on NVMe, not decompressing -- and 16 saturates it.
# Host peak is roughly (--lookahead + --workers) x 222 MiB, about 9 GB at the defaults.
MAX_WORKERS = 64
COLS = ["pdb", "iface", "seed", "iptm_blind", "iptm_mean_blind", "n_token", "source"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default=f"{ROOT}/training/fold")
    ap.add_argument("--out", default=f"{ROOT}/training/fold/poseblind_iptm.csv")
    ap.add_argument("--roles", default=f"{ROOT}/training/fold/chain_roles_all.csv")
    ap.add_argument("--pool-csv", default=f"{ROOT}/training/combined/pool.csv")
    ap.add_argument("--indices", default=f"{ROOT}/training/prep/all857_indices.csv")
    ap.add_argument("--bio-dir", default=f"{ROOT}/training/prep/job_bioassembly")
    ap.add_argument("--mmcif-dir", default=f"{ROOT}/training/prep/job_cifs")
    ap.add_argument("--msa-root", default=f"{ROOT}/building_msa/work/mmcif_msa")
    ap.add_argument("--seq-index",
                    default=f"{ROOT}/building_msa/work/pdb_seqs/seq_to_pdb_index.json")
    ap.add_argument("--crop-size", type=int, default=3400)
    ap.add_argument("--ckpt-dir", default="/home/ebrahim/checkpoint")
    ap.add_argument("--model-name", default="protenix-v2")
    ap.add_argument("--only", default="", help="comma-separated pdb ids")
    ap.add_argument("--limit-units", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16,
                    help=f"trunk reader threads, ceiling {MAX_WORKERS}. They are disk-bound: "
                         "16 saturates the NVMe on this box and each queued unit holds its whole "
                         "~222 MiB host dict, so more threads cost memory before throughput.")
    ap.add_argument("--lookahead", type=int, default=0,
                    help="units allowed in the queue ahead of the GPU. 0 = 3x --workers. Under "
                         "--trunk-memmap a queued unit holds a MAPPING, not a 222 MiB heap "
                         "buffer, so the depth costs page cache the kernel can reclaim rather "
                         "than resident heap; without it host peak is (lookahead + workers) x "
                         "222 MiB and the depth has to stay small.")
    ap.add_argument("--trunk-memmap", type=int, default=1,
                    help="map z_trunk in place instead of read()ing it into a heap buffer. The "
                         "read path goes through np.load's zipfile, which is Python-level and "
                         "holds the GIL, so N reader threads did the work of about one; a mapping "
                         "moves the bytes in the kernel and the prefault below releases the GIL. "
                         "0 restores the np.load path.")
    ap.add_argument("--empty-cache-tokens", type=int, default=1500,
                    help="call torch.cuda.empty_cache() after a unit only above this token "
                         "count. Unconditionally it syncs and frees on every unit and the next "
                         "one re-allocates ~250 MiB; 0 restores the old behaviour.")
    ap.add_argument("--feat-lookahead", type=int, default=4,
                    help="structures whose dataset item is built ahead of the GPU. Each holds a "
                         "host feature dict, so a few is enough to cover the ~5 s build.")
    ap.add_argument("--report-every", type=int, default=50,
                    help="units between progress lines")
    ap.add_argument("--verify-blind", type=int, default=1,
                    help="before scoring anything, prove the pose cannot reach the output: score "
                         "two different poses of the first unit and require identical PAE "
                         "logits. 0 skips it, which also removes the only reason to trust the "
                         "numbers this writes.")
    a = ap.parse_args()

    if a.workers > MAX_WORKERS:
        print(f"  --workers {a.workers} is over the {MAX_WORKERS} ceiling; using {MAX_WORKERS}")
        a.workers = MAX_WORKERS
    look = a.lookahead or 3 * a.workers

    import numpy as np
    import torch
    import phase_j_build_cache as BC
    import phase_j_dataset as DS
    import phase_j_rescore_cache as RC
    import rank_loss as RKL
    from protenix.data.pipeline.dataset import get_datasets
    from protenix.model.protenix import update_input_feature_dict

    units = collections.defaultdict(list)
    for p in sorted(glob.glob(f"{a.fold}/trunks/*/*.npz")):
        units[os.path.basename(os.path.dirname(p))].append(p)
    if a.only:
        keep = {x.strip() for x in a.only.split(",") if x.strip()}
        units = {k: v for k, v in units.items() if k in keep}

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if not os.path.exists(a.out):
        with open(a.out, "w", newline="") as fh:
            csv.writer(fh).writerow(COLS)
    with open(a.out) as fh:
        _hdr = next(csv.reader(fh), [])
    if _hdr != COLS:
        raise SystemExit(f"STOP: {a.out} has header {_hdr}, expected {COLS}. Move the older file "
                         f"aside rather than appending rows under the wrong names.")
    done = set()
    with open(a.out) as fh:
        for r in csv.DictReader(fh):
            try:
                done.add((r["pdb"], int(r["seed"])))
            except (KeyError, TypeError, ValueError):
                continue

    todo = [(p, u) for p in sorted(units) for u in units[p]
            if (p, int(os.path.basename(u)[:-4].split("_")[-1])) not in done]
    if a.limit_units:
        todo = todo[:int(a.limit_units)]
    print(f"{len(units)} structure(s), {sum(len(v) for v in units.values())} unit(s), "
          f"{len(done)} already scored, {len(todo)} to do", flush=True)
    if not todo:
        print("nothing to do")
        return

    dev = torch.device("cuda")
    t0 = time.perf_counter()
    cfg = DS.build_configs(a.crop_size, a.indices, a.bio_dir, a.mmcif_dir, a.msa_root,
                           a.seq_index, a.msa_root)
    err = os.path.join(ROOT, "training", "prep", "dataset_errors")
    os.makedirs(err, exist_ok=True)
    train, _ = get_datasets(cfg, err)
    byp = BC.merged_lookup(train)
    model, mcfg = RC.build_model(a.ckpt_dir, a.model_name, dev)

    # CUT THE POSE PATHWAY. These two weights are the whole of it; see the module docstring.
    head = model.confidence_head
    cut = []
    for name in ("linear_no_bias_d", "linear_no_bias_d_wo_onehot"):
        lin = getattr(head, name)
        with torch.no_grad():
            lin.weight.zero_()
            if getattr(lin, "bias", None) is not None:
                lin.bias.zero_()
        cut.append(f"{name}{tuple(lin.weight.shape)}")
    print(f"setup {time.perf_counter() - t0:.0f}s   pose pathway zeroed: {', '.join(cut)}",
          flush=True)

    roles_join = RKL.load_roles(a.roles)
    pairs = collections.defaultdict(list)
    with open(a.pool_csv) as fh:
        for r in csv.DictReader(fh):
            ifc = f"{r['pdb']}_{r['chain1']}{r['chain2']}"
            pr = RKL.parse_iface(ifc, roles_join)
            if pr is not None:
                pairs[pr[0]].append((ifc, (int(pr[1][0]), int(pr[1][1]))))
    print(f"{sum(len(v) for v in pairs.values())} interface(s) over {len(pairs)} structure(s) "
          f"-> {os.path.relpath(a.out, ROOT)}", flush=True)

    def featurise(pdb, raw=None):
        f = raw if raw is not None else train[byp[pdb][0]]["input_feature_dict"]
        f = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in f.items()}
        f = model.relative_position_encoding.generate_relp(f)
        return update_input_feature_dict(f)

    def pae_for(feat, s_inputs, s_trunk, zt, x):
        """PAE logits for one pose set. With the pathway cut, x cannot change the result."""
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _pl, pae, _pd, _rs = model.run_confidence_head(
                input_feature_dict=feat, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=zt,
                pair_mask=None, x_pred_coords=x,
                triangle_multiplicative=mcfg.triangle_multiplicative,
                triangle_attention=mcfg.triangle_attention,
                inplace_safe=False, chunk_size=None)
        return pae.detach().float()

    # ---- prove the pose cannot reach the output ------------------------------------------
    if a.verify_blind:
        vpdb, vup = todo[0]
        feat = featurise(vpdb)
        fh_, s_inputs, s_trunk, zt, poses, _nc = RC.load_unit(vup, dev)
        n_atom = int(feat["atom_to_token_idx"].shape[-1])
        g = torch.Generator(device="cpu").manual_seed(0)
        xa = torch.randn(1, n_atom, 3, generator=g).to(dev) * 10.0
        xb = torch.randn(1, n_atom, 3, generator=g).to(dev) * 10.0
        pa, pb = pae_for(feat, s_inputs, s_trunk, zt, xa), pae_for(feat, s_inputs, s_trunk, zt, xb)
        same = bool(torch.equal(pa.to(dev), pb.to(dev)))
        delta = float((pa.to(dev) - pb.to(dev)).abs().max())
        print(f"  blind check on {vpdb}: two random poses, max |dPAE| {delta:.3e}, "
              f"identical {same}", flush=True)
        if not same:
            raise SystemExit(
                "STOP: the pose still changes the PAE logits after zeroing both pose linears, so "
                "there is a second pose pathway this script does not know about and the numbers "
                "it would write are not pose-blind. Find it before rerunning.")
        del fh_, s_inputs, s_trunk, zt, poses, xa, xb, pa, pb
        torch.cuda.empty_cache()

    # ---- the pipeline --------------------------------------------------------------------
    # READ OFF-THREAD, SCORE ON IT. read_unit_host issues no CUDA work, which is the whole reason
    # it can run in a thread; unit_from_host and the forward stay on the main thread because only
    # one thread may ever talk to the device.
    stop = threading.Event()

    def prefault(host):
        """Pull every mapped page in, off the main thread, without holding the GIL.

        A mapping is lazy, so without this the disk read simply MOVES into unit_from_host's
        host-to-device copy on the main thread -- phase_j_rescore_cache.load_unit's docstring says
        so -- and the GPU waits exactly as long as before. One byte per 4 KiB page is enough to
        fault the whole member in, and the strided reduction runs in numpy's C loop, which drops
        the GIL and therefore actually parallelises across reader threads.
        """
        for k, v in host.items():
            if isinstance(v, np.memmap):
                v.view(np.uint8)[::4096].sum()

    def read_one(up):
        h = RC.read_unit_host(up, memmap=bool(a.trunk_memmap))
        prefault(h)
        return h

    # IN todo ORDER, WHICH IS pdb ORDER. The first version handed reader i every workers-th unit
    # and consumed whatever finished first, so arrivals interleaved structures and the one-entry
    # feature cache was rebuilt almost every unit: 27 featurisations for 50 units, where 856
    # structures over 7,309 units needs about 6 per 50. featurise is ~5 s of CPU, so that single
    # ordering mistake WAS the 2.69 s/unit the timers found and the reason the GPU idled. A
    # bounded window of futures keeps the same prefetch depth while delivering in order.
    read_pool = ThreadPoolExecutor(max_workers=a.workers)
    feat_pool = ThreadPoolExecutor(max_workers=max(2, a.workers // 8))
    pending = collections.deque()
    src = iter(todo)

    # AND THE CPU HALF OF featurise RUNS AHEAD TOO. train[...] is the dataset item build, pure
    # host work that releases the GIL, so the next structures' items are built while the GPU is
    # busy on this one; only the .to(dev)/generate_relp half has to stay on the main thread.
    #
    # ON ITS OWN CURSOR OVER THE DISTINCT STRUCTURES, not opportunistically inside the read pump.
    # Tying it to the pump meant a structure first seen while the lookahead was full was passed
    # over and never revisited -- the read cursor had already moved on -- so it paid the ~5 s
    # build on the main thread with the GPU idle. This advances structure by structure in todo
    # order and therefore cannot skip one.
    pdb_order, _seen = [], set()
    for _p, _ in todo:
        if _p not in _seen:
            _seen.add(_p)
            pdb_order.append(_p)
    raw_feat = {}
    feat_cursor = [0]

    def pump_feat():
        while len(raw_feat) < a.feat_lookahead and feat_cursor[0] < len(pdb_order):
            nxt = pdb_order[feat_cursor[0]]
            feat_cursor[0] += 1
            if nxt in byp:
                raw_feat[nxt] = feat_pool.submit(
                    lambda q_: train[byp[q_][0]]["input_feature_dict"], nxt)

    def pump():
        while len(pending) < look:
            try:
                pdb, up = next(src)
            except StopIteration:
                break
            pending.append((pdb, up, read_pool.submit(read_one, up)))
        pump_feat()

    pump()

    feat_cache, cpu_feat_cache = {}, {}
    n_tok_last = 0
    n_ok = n_fail = n_rows = 0
    # WHERE THE TIME GOES, PER STAGE. The GPU sat at 0% through the first 60 units, so the cost is
    # not the confidence head and a single units/h figure cannot say which of the host-side stages
    # it is. Five perf_counter pairs against a ~2 s unit is free.
    span = collections.Counter()
    t_start = time.perf_counter()
    try:
        for i in range(1, len(todo) + 1):
            # THE WAIT IS THE MEASUREMENT. Everything else was already timed and summed to
            # 0.33 s against a 2.3 s unit; the missing 1.9 s was here, and nothing said so.
            _tl = time.perf_counter()
            _tw = _tl
            pdb, up, fut = pending.popleft()
            try:
                host, err_ = fut.result(), None
            except Exception as e:                            # noqa: BLE001
                host, err_ = None, e
            span["wait"] += time.perf_counter() - _tw
            pump()
            unit = os.path.basename(up)[:-4]
            sd = int(unit.split("_")[-1]) if unit.split("_")[-1].isdigit() else 0
            if err_ is not None:
                print(f"  {pdb}/{unit}: read failed, {type(err_).__name__}: {err_}", flush=True)
                n_fail += 1
                continue
            try:
                if pdb not in byp:
                    raise KeyError(f"{pdb} is not in the dataset")
                if pdb not in feat_cache:
                    # ONE ENTRY. The dict is ~N_token^2 on the device and every unit of a
                    # structure shares it, but holding all 856 would not fit.
                    _t = time.perf_counter()
                    feat_cache.clear()
                    cpu_feat_cache.clear()
                    _fut = raw_feat.pop(pdb, None)
                    span["featurise_prefetched"] += 1 if _fut is not None else 0
                    feat_cache[pdb] = featurise(pdb, _fut.result() if _fut else None)
                    pump_feat()
                    span["featurise"] += time.perf_counter() - _t
                    span["featurise_n"] += 1
                feat = feat_cache[pdb]
                # ONCE. unit_from_host is the host-to-device copy of ~222 MiB; calling it twice to
                # get the fingerprint and the tensors separately would double the PCIe traffic
                # that this whole pipeline exists to hide.
                _t = time.perf_counter()
                fh_, s_inputs, s_trunk, zt, _poses, _nc = RC.unit_from_host(host, dev)
                span["h2d"] += time.perf_counter() - _t
                # THE FEAT SIDE OF THE CHECK IS CONSTANT PER STRUCTURE, so it is copied to the
                # host once and reused; only the trunk's fingerprint changes per unit.
                _t = time.perf_counter()
                if pdb not in cpu_feat_cache:
                    cpu_feat_cache.clear()
                    cpu_feat_cache[pdb] = {
                        k: (v.detach().cpu() if torch.is_tensor(v) else v)
                        for k, v in feat.items()}
                BC.check_alignment({k: (v.detach().cpu() if torch.is_tensor(v) else v)
                                    for k, v in fh_.items()},
                                   cpu_feat_cache[pdb], pdb)
                span["align"] += time.perf_counter() - _t
                n_atom = int(feat["atom_to_token_idx"].shape[-1])
                x = torch.zeros(1, n_atom, 3, device=dev)
                _t = time.perf_counter()
                lg = pae_for(feat, s_inputs, s_trunk, zt, x)
                one = (lg[0:1] if lg.dim() == 4 else lg[0][0:1]).to(dev)
                torch.cuda.synchronize()
                span["head"] += time.perf_counter() - _t
                n_tok = int(feat["asym_id"].reshape(-1).shape[0])
                n_tok_last = n_tok
                _t = time.perf_counter()
                rows = []
                for ifc, pr_ in pairs.get(pdb, ()):
                    sc_ = RKL.iptm(one, feat, mcfg, pr_)
                    if sc_ is None:
                        continue
                    sm_ = RKL.iptm_pooled(one, feat, mcfg, pr_, pool="mean")
                    rows.append([pdb, ifc, sd, round(float(sc_), 6),
                                 (round(float(sm_), 6) if sm_ is not None else ""),
                                 n_tok, "poseblind"])
                span["iptm"] += time.perf_counter() - _t
                if rows:
                    with open(a.out, "a", newline="") as fh:
                        csv.writer(fh).writerows(rows)
                    n_rows += len(rows)
                n_ok += 1
                del fh_, s_inputs, s_trunk, zt, lg, one, x
            except Exception as e:                            # noqa: BLE001
                import traceback as _tb
                print(f"  {pdb}/{unit}: {type(e).__name__}: {e}\n" + _tb.format_exc(), flush=True)
                n_fail += 1
            finally:
                host = None
                # ONLY FOR THE BIG ONES. empty_cache syncs and returns every block to the driver,
                # so the next unit re-allocates its ~250 MiB z_trunk from scratch; paying that on
                # all 9,799 units to protect the handful over 2,000 tokens is the wrong trade.
                if n_tok_last > int(a.empty_cache_tokens):
                    _t = time.perf_counter()
                    torch.cuda.empty_cache()
                    span["empty_cache"] += time.perf_counter() - _t
            span["loop"] += time.perf_counter() - _tl
            if i % a.report_every == 0 or i == len(todo):
                el = (time.perf_counter() - t_start) / 60
                rate = i / el * 60
                named = ("wait", "h2d", "align", "head", "iptm", "empty_cache", "featurise")
                sp = "  ".join(f"{k} {span[k] / i:.2f}s" for k in named)
                # NOTHING UNACCOUNTED. Two holes have already hidden in this loop -- the queue
                # wait and featurise -- each found only after a rate that the named stages could
                # not explain, so the residual is printed rather than inferred.
                sp += (f"  other {(span['loop'] - sum(span[k] for k in named)) / i:.2f}s"
                       f"   featurised {span['featurise_n']}"
                       f" ({span['featurise_prefetched']} prefetched)"
                       f"   window {len(pending)}/{look}")
                print(f"  [{i}/{len(todo)}] {n_ok} ok, {n_fail} failed, {n_rows} row(s), "
                      f"{el:.1f} min ({rate:.0f}/h), "
                      f"~{(len(todo) - i) / max(rate, 1e-9):.1f} h left   per unit: {sp}",
                      flush=True)
    finally:
        stop.set()
        for _p, _u, _f in pending:
            _f.cancel()
        for _f in raw_feat.values():
            _f.cancel()
        read_pool.shutdown(wait=False, cancel_futures=True)
        feat_pool.shutdown(wait=False, cancel_futures=True)

    print(f"DONE  {n_ok} unit(s), {n_fail} failed, {n_rows} row(s) -> "
          f"{os.path.relpath(a.out, ROOT)}", flush=True)


if __name__ == "__main__":
    main()
