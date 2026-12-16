"""Probe a real frozen pose and the installed scoring APIs."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import numpy as np

from physics import (TERMS, build_chemistry, edge_energies, indexed_atoms, measure,
                     neighbors, read_atoms, sasa, sc_value)

root = Path(sys.argv[1])
key = sys.argv[2] if len(sys.argv) > 2 else "msa_006659b2a0ff5b1e6ac15029"
job, = json.loads((root / "msa_only_jobs/protenix" / f"{key}-final-updated.json").read_text())
seqs = {s["proteinChain"]["id"][0]: s["proteinChain"]["sequence"] for s in job["sequences"]}
with (root / "msa_only_jobs/chain_roles.csv").open() as f:
    roles = {r["model_chain"]: r["role"] for r in csv.DictReader(f) if r["input_id"] == key}
arc = root / "train_generation/cache" / f"{key}-s500000" / "poses.tar.zst"
wanted = json.loads((arc.parent / "trunk.json").read_text())["poses"][0]["pose_cif"]
with tarfile.open(fileobj=io.BytesIO(subprocess.check_output(["zstd", "-qdc", str(arc)]))) as t:
    cif = t.extractfile(wanted).read()
chains = tuple(sorted(seqs))
ab = [i for i,c in enumerate(chains) if roles[c] != "antigen"]
ag = [i for i,c in enumerate(chains) if roles[c] == "antigen"]
started = time.monotonic()
print("real atoms")
atoms = read_atoms(cif, seqs, chains)
idx = indexed_atoms(atoms)
print("neighbor checks",len(atoms.xy))
print([(a,g,len(neighbors(atoms,idx[a],idx[g])[0])) for a in ab for g in ag])
print("sasa")
sasa(atoms, idx, set(ab+ag))
print("chemistry")
chem = build_chemistry(atoms,key)
print("edge traversal",len(chem["bonds"]))
edge_values=edge_energies(chem,atoms,{i:set(ag) for i in ab})
print("score weights", dict(zip(TERMS,[chem["score"].get_weight(t) for t in chem["terms"]])))
pose, rosetta, score = (chem[k] for k in ("p","r","score"))
error=np.zeros(len(TERMS))
audited=0
for (a,g),edges in edge_values.items():
    chain_a,chain_g=(int(pose.chain(chem["res_to_pose"][int(np.flatnonzero(atoms.res_chain==c)[0])]))
                     for c in (a,g))
    selected=pose.split_by_chain(chain_a)
    selected.append_pose_by_jump(pose.split_by_chain(chain_g),1)
    direct=rosetta.core.scoring.sc.ShapeComplementarityCalculator()
    assert direct.Init() and direct.Calc(selected,1)
    sides=[np.flatnonzero(atoms.res_chain==c) for c in (a,g)]
    value,status=sc_value(chem,sides)
    assert status==0
    direct_value=float(direct.GetResults().sc)
    np.testing.assert_allclose(value,direct_value,atol=1e-5,rtol=0)
    print("direct two-chain Sc",chains[a],chains[g],value,direct_value)
    for a_index,g_index,*observed in edges:
        v,w=(pose.residue(chem["res_to_pose"][i]) for i in (a_index,g_index))
        direct_energy=rosetta.core.scoring.EMapVector()
        score.eval_ci_2b(v,w,pose,direct_energy)
        score.eval_cd_2b(v,w,pose,direct_energy)
        error=np.maximum(error,np.abs(np.array(observed[:len(TERMS)])-
                          np.array([direct_energy[t] for t in chem["terms"]])))
        audited+=1
print("independent pair evaluation",audited,"max abs error",dict(zip(TERMS,error.tolist())))
np.testing.assert_allclose(error,0,atol=1e-5,rtol=0)
qualifying=[bond for bond in chem["bonds"] if bond[-1] and atoms.chain[bond[0]]!=atoms.chain[bond[1]]]
print("direct qualifying cross hydrogen bonds",len(qualifying),
      "with backbone donor or acceptor",sum(atoms.name[b[0]]=="N" or atoms.name[b[1]] in {"O","OXT"}
                                             for b in qualifying))
print("full feature path")
a, rows, checks, timing = measure(cif,seqs,chains,ab,ag,key)
for pair, status, sc_status, *_ in rows:
    print(status, sc_status, {k:v for k,v in pair.items() if k in
                             ("sc","area_a","area_g","fa_atr","fa_rep","fa_elec","qualifying_cross_hbonds")})
print("checks", {k:(len(v) if isinstance(v, list) else v) for k,v in (checks or {}).items()})
print("timing",timing,"wall",time.monotonic()-started)
