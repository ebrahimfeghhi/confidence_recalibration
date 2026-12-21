"""Verify/reuse exact-query or contiguous-subsequence MSAs; search missing queries."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from Bio.SeqUtils import seq1

HOME=Path.home()
F=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
BUILD=HOME/'confidence_recalibration/extra_training/building_msa/work/mmcif_msa'
MAX_ROWS=4092


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def records(path):
    with path.open() as f:
        name=None;seq=[]
        for line in f:
            line=line.strip()
            if not line:continue
            if line.startswith('>'):
                if name is not None:yield name,''.join(seq)
                name=line;seq=[]
            elif name is not None:seq.append(line)
            else:raise ValueError(f'No FASTA header: {path}')
        if name is not None:yield name,''.join(seq)


def query_sequence(path):
    _,raw=next(records(path));query=''.join(c for c in raw if not c.islower() and c not in '-.')
    if query!=raw:raise ValueError(f'Noncanonical first MSA row: {path}')
    return query


def pdb_sequences(path):
    residues=defaultdict(dict)
    for line in path.read_text().splitlines():
        if line.startswith('ATOM  '):
            chain=line[21];key=line[22:27];name=line[17:20]
            assert key not in residues[chain] or residues[chain][key]==name
            residues[chain][key]=name
    assert set(residues)=={'H','L','B'}
    return {chain:''.join(seq1(name) for name in rs.values()) for chain,rs in residues.items()}


def project(path, parent, query, start, out):
    end=start+len(query);assert parent[start:end]==query and query_sequence(path)==parent
    n=0
    with out.open('w') as f:
        for name,alignment in records(path):
            if n>=MAX_ROWS:break
            sequence=alignment.replace('.','')
            # Every match column contains one uppercase residue or deletion; lowercase insertions precede it.
            cols=re.findall('[a-z]*[A-Z-]',sequence)
            if len(cols)!=len(parent):raise ValueError(f'MSA width mismatch: {path}, {name}')
            selected=cols[start:end];selected[0]=selected[0].lstrip('abcdefghijklmnopqrstuvwxyz')
            projected=''.join(selected)
            if n==0:assert projected==query
            if projected.replace('-','').islower() or all(c=='-' for c in projected if not c.islower()):continue
            f.write(name+'\n'+projected+'\n');n+=1
    assert n>0 and query_sequence(out)==query
    return n


def run(root):
    sources=json.loads((root/'source_manifest.json').read_text())['poses']
    primary=[p for p in sources if p['primary_benchmark']]
    by_complex=defaultdict(dict)
    for p in primary:by_complex[p['complex_id']][p['label']]=pdb_sequences(root/p['path'])
    sequences={}
    for cid,poses in by_complex.items():
        assert poses['high-quality']==poses['incorrect'],cid
        sequences[cid]=poses['high-quality']
    atomic(root/'complex_sequences.json',sequences)
    queries=sorted(set(q for chains in sequences.values() for q in chains.values()))
    cache_paths=set(BUILD.glob('*/non_pairing.a3m'))
    for job in (F/'msa_only_jobs/protenix').glob('*.json'):
        for entry in json.loads(job.read_text())[0]['sequences']:
            path=Path(entry['proteinChain']['unpairedMsaPath'])
            if path.is_file():cache_paths.add(path)
    candidates=defaultdict(list)
    for path in sorted(cache_paths):
        try:q=query_sequence(path)
        except (ValueError,StopIteration,UnicodeError):continue
        if any(query in q for query in queries):candidates[q].append(path)
    dest=root/'msa';dest.mkdir(exist_ok=True)
    provenance_path=root/'msa_manifest.json'
    provenance=json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
    missing=[]
    for q in queries:
        key=hashlib.sha256(q.encode()).hexdigest();out=dest/f'{key}.a3m'
        if key in provenance and out.exists():
            assert digest(out)==provenance[key]['sha256'] and query_sequence(out)==q
            continue
        parents=sorted((parent for parent in candidates if q in parent),key=lambda parent:(len(parent)-len(q),parent))
        found=False
        for parent in parents:
            # If a query occurs more than once in a parent, the positional correspondence is ambiguous.
            pos=parent.find(q)
            if parent.find(q,pos+1)>=0:continue
            for source in candidates[parent]:
                tmp=out.with_suffix('.tmp')
                try:n=project(source,parent,q,pos,tmp)
                except (ValueError,AssertionError):
                    tmp.unlink(missing_ok=True);continue
                tmp.replace(out)
                provenance[key]=dict(query=q,path=str(out.relative_to(root)),sha256=digest(out),rows=n,method='exact' if parent==q else 'contiguous_projection',source=str(source),source_sha256=digest(source),parent_query=parent,parent_start=pos,parent_end=pos+len(q))
                found=True;break
            if found:break
        if not found:missing.append(q)
    atomic(provenance_path,provenance);atomic(root/'msa_missing.json',missing)
    print(f'Unique queries {len(queries)}: {len(provenance)} reused, {len(missing)} require search',flush=True)
    if missing and '--remote-search' in sys.argv:
        os.environ['BIOEMU2_MSA_CACHE']=str(root/'colabfold_cache')
        from bioemu2.msa.colabfold import cached_colabfold_msa
        # These sequences are from the public benchmark. Submit a single deduplicated batch.
        alignments=cached_colabfold_msa(missing,use_env=True,use_pairing=False)
        for q,text in zip(missing,alignments,strict=True):
            key=hashlib.sha256(q.encode()).hexdigest();out=dest/f'{key}.a3m';raw=dest/f'{key}.remote.a3m';raw.write_text(text)
            n=project(raw,q,q,0,out)
            provenance[key]=dict(query=q,path=str(out.relative_to(root)),sha256=digest(out),rows=n,method='colabfold_unpaired_env',source=str(raw.relative_to(root)),source_sha256=digest(raw))
            atomic(provenance_path,provenance)
        atomic(root/'msa_missing.json',[])
    print(f'MSA ready {len(provenance)}/{len(queries)}',flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
