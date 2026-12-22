"""Independently verify every output row against the frozen original master and provenance."""
import csv,gzip,json,math
from pathlib import Path
from recover45 import D,OUTPUT,OUTPUT_PARTIAL,SEEDS,digest,drop_cache,atomic


def main():
    report=json.loads((D/'summary.json').read_text());source=Path(report['source_master']['archive']);assert digest(source)==report['source_master']['sha256'];assert digest(OUTPUT)==report['output']['sha256'];assert digest(OUTPUT_PARTIAL)==report['output_with_partial']['sha256']
    expected={}
    with gzip.open(D/'recovered_global_iptm_provenance.csv.gz','rt',newline='') as f:
        for r in csv.DictReader(f):
            key=(r['input_id'],int(r['seed']),int(r['sample_id']));assert key not in expected;value=float(r['global_iptm']);assert 0<=value<=1 and math.isfinite(value);expected[key]=value
    count=0;primary_count=0;seen=set();primary_seen=set()
    with source.open(newline='') as original,OUTPUT_PARTIAL.open(newline='') as new,OUTPUT.open(newline='') as primary:
        a=csv.DictReader(original);b=csv.DictReader(new);c=csv.DictReader(primary);assert c.fieldnames==b.fieldnames;assert b.fieldnames==['global_iptm' if k=='iptm' else k for k in a.fieldnames]
        for row in a:
            seed=int(row['seed']);key=(row['input_id'],seed,int(row['sample_id']))
            if seed not in SEEDS or key not in expected:continue
            current=next(b);assert float(current.pop('global_iptm'))==expected[key];row.pop('iptm');assert current==row
            seen.add(key);count+=1
            if seed<500005:
                primary_row=next(c);assert float(primary_row.pop('global_iptm'))==expected[key] and primary_row==row;primary_count+=1;primary_seen.add(key)
        assert next(b,None) is None and seen==set(expected) and next(c,None) is None
    assert primary_count==1286550 and len(primary_seen)==374850
    assert count==sum(r['published_rows'] for r in report['coverage'].values())
    drop_cache(source);drop_cache(OUTPUT);drop_cache(OUTPUT_PARTIAL);atomic(D/'independent_verification.json',dict(primary_verified_rows=primary_count,primary_verified_poses=len(primary_seen),primary_sha256=report['output']['sha256'],combined_verified_rows=count,combined_verified_poses=len(seen),combined_sha256=report['output_with_partial']['sha256'],unchanged_source_columns=True,all_provenance_scores_matched=True));print(primary_count,len(primary_seen),count,len(seen))

if __name__=='__main__':main()
