"""Write a separate global-iPTM master and verified pose-level coverage reports."""
import csv
import gzip
import hashlib
import json
import math
import os
from collections import Counter,defaultdict
from pathlib import Path
import sqlite3
import time
from recover45 import A,D,F,OLDER,P,SOURCE,OUTPUT,OUTPUT_PARTIAL,SEEDS,EXPECTED,atomic,digest,drop_cache,tasks


def main():
    jobs,inventory=tasks();by_key={j['key']:j for j in jobs};assert len(by_key)==EXPECTED
    source=json.loads((D/'source_master.json').read_text());archive=Path(source['archive']);assert digest(archive)==source['sha256']
    naboo=json.loads((D/'naboo_trunk_inventory.json').read_text())
    database=sqlite3.connect(f'file:{D}/recovery.sqlite?mode=ro',uri=True)
    recovered={};assert database.execute('SELECT COUNT(*) FROM recovered').fetchone()[0]==EXPECTED
    coverage=Counter();per_seed=defaultdict(Counter);per_input=defaultdict(Counter);backend_counts=defaultdict(Counter);reasons=Counter();provenance_counts=Counter();trunk_counts=Counter();missing_native=Counter();errors=0
    missing_fieldnames=['input_id','split','seed','sample_id','backend','pose_archive','pose_member','reason','remaining_options','exact_trunk_archive','exact_trunk_member','exact_trunk_sha256','validation_errors','has_native_dockq']
    prov_fieldnames=['input_id','split','seed','sample_id','backend','pose_archive','pose_member','pose_archive_sha256','global_iptm','confidence_source','summary_sha256']
    tmp_missing=D/'missing_global_iptm.csv.tmp';tmp_prov=D/'recovered_global_iptm_provenance.csv.gz.tmp'
    with tmp_missing.open('w',newline='') as mf,gzip.open(tmp_prov,'wt',newline='') as pf:
        m=csv.DictWriter(mf,fieldnames=missing_fieldnames,lineterminator='\n');m.writeheader();pv=csv.DictWriter(pf,fieldnames=prov_fieldnames,lineterminator='\n');pv.writeheader()
        for key,payload in database.execute('SELECT key,payload FROM recovered ORDER BY key'):
            task=by_key[key];rows=json.loads(payload);assert len(rows)==30 and [r['sample_id'] for r in rows]==list(range(30));split=task['split'];ident=task['input_id'];seed=task['seed'];backend=task['backend'];values={};known=0
            has_native=any({tuple(sorted(pair)) for pair in inventory['native'][ref]} & {tuple(sorted(pair)) for pair in inventory['chains'][ref]} for ref in inventory['inputs'][ident]['instances'])
            if not has_native:missing_native[split]+=30
            imported_code=task['members'][0].split('_')[1] if backend=='pytorch_import' else None
            for r in rows:
                index=r['sample_id'];assert r['member']==task['members'][index]
                identity=dict(input_id=ident,split=split,seed=seed,sample_id=index,backend=backend,pose_archive=task['archive'],pose_member=r['member']);errors+=bool(r['validation_errors'])
                if r['global_iptm'] is not None:
                    value=r['global_iptm'];assert math.isfinite(value) and 0<=value<=1 and r['source'] and len(r['summary_sha256'])==64
                    values[index]=value;known+=1;pv.writerow(dict(identity,pose_archive_sha256=task['archive_sha256'],global_iptm=value,confidence_source=r['source'],summary_sha256=r['summary_sha256']));provenance_counts[backend]+=1
                else:
                    reason=r['reason'];option=r['remaining_options'];assert reason
                    trunk={}
                    if backend=='pytorch_import':
                        trunk=naboo.get(f'{imported_code}:{seed}',{})
                        if trunk:
                            option='Restore checksum-verified original PyTorch trunk from Naboo; after approval replay original confidence on exact retained coordinates and verify prior pair scores.';trunk_counts['naboo_verified_receipt']+=1
                        else:
                            local=OLDER/'trunks'/imported_code/f'free_{seed}.npz'
                            if local.is_file():
                                trunk=dict(archive=str(local),member='',sha256=digest(local));option='Original local PyTorch trunk candidate; verify provenance, then approved confidence replay.';trunk_counts['local_candidate']+=1
                            else:option='No retained exact trunk identified on Alderaan or in Naboo receipts; recover a verified backup or assess trunk replay fidelity after approval.';trunk_counts['not_found']+=1
                    elif backend=='cuda_pose_only':
                        option='Original CUDA trunk and confidence were discarded by pose-only export; exact score cannot be reconstructed from coordinates or pair iPTM. Approved trunk replay would need a fidelity study.';trunk_counts['cuda_discarded']+=1
                    m.writerow(dict(identity,reason=reason,remaining_options=option,exact_trunk_archive=trunk.get('archive',''),exact_trunk_member=trunk.get('member',''),exact_trunk_sha256=trunk.get('sha256',''),validation_errors=r['validation_errors'],has_native_dockq=int(has_native)));reasons[reason]+=1
            recovered[key]=values;status='full' if known==30 else 'partial' if known else 'none';per_seed[split,seed].update(dict(expected=30,recovered=known,missing=30-known,**{status:1}));per_input[split,ident].update(dict(expected=30,recovered=known,missing=30-known));backend_counts[split,backend].update(dict(expected=30,recovered=known,missing=30-known,**{status:1}));coverage[split,'recovered']+=known;coverage[split,'expected']+=30;coverage[split,status]+=1
    tmp_missing.replace(D/'missing_global_iptm.csv');tmp_prov.replace(D/'recovered_global_iptm_provenance.csv.gz')
    assert len(recovered)==EXPECTED and sum(coverage[s,'expected'] for s in ('train','val'))==1124550
    # Keep all original interface rows, including no-native-contact rows, for each verified score.
    expected_interfaces={ident:{(ref,*sorted(pair)) for ref in v['instances'] for pair in inventory['chains'][ref]} for ident,v in inventory['inputs'].items()}
    expected_native={ident:{(ref,*sorted(pair)) for ref in v['instances'] for pair in inventory['native'][ref]} for ident,v in inventory['inputs'].items()}
    seen=defaultdict(dict);row_counts=Counter();row_native_missing=Counter();missing_rows=D/'missing_dockq_rows.csv.gz';tmp_rows=D/'missing_dockq_rows.csv.gz.tmp';tmp_output=OUTPUT.with_suffix('.csv.tmp');tmp_partial=OUTPUT_PARTIAL.with_suffix('.csv.tmp')
    with archive.open(newline='') as orig,tmp_output.open('w',newline='') as stream,tmp_partial.open('w',newline='') as partial_stream,gzip.open(tmp_rows,'wt',newline='') as md:
        reader=csv.DictReader(orig);fields=reader.fieldnames;assert 'iptm' in fields and 'global_iptm' not in fields
        newfields=['global_iptm' if name=='iptm' else name for name in fields];writer=csv.DictWriter(stream,fieldnames=newfields,lineterminator='\n');writer.writeheader();partial_writer=csv.DictWriter(partial_stream,fieldnames=newfields,lineterminator='\n');partial_writer.writeheader();no_dq=csv.DictWriter(md,fieldnames=[name for name in fields if name!='iptm'],lineterminator='\n');no_dq.writeheader()
        for row in reader:
            seed=int(row['seed']);split=row['split'];ident=row['input_id']
            if seed not in SEEDS:continue
            key=f'{ident}-s{seed}';task=by_key[key];assert split==task['split'];sample=int(row['sample_id']);assert 0<=sample<30
            assert (row['pose_archive'],row['pose_member'])==(task['archive'],task['members'][sample])
            pair=(row['instance'],row['ref_chain1'],row['ref_chain2']);assert pair in expected_interfaces[ident]
            bits=seen[key].setdefault(pair,0);assert not (bits>>sample)&1, f'duplicate evaluation row {key} {pair} {sample}';seen[key][pair]=bits|(1<<sample)
            row_counts[split,'original_15seed_rows']+=1
            if pair in expected_native[ident]:assert row['status']=='scored' and 0<=float(row['dockq'])<=1
            else:
                assert row['status']=='no_native_contact' and not row['dockq'];row_native_missing[split]+=1;no_dq.writerow({k:v for k,v in row.items() if k!='iptm'})
            if sample in recovered[key]:
                # Preserve exact DockQ text and all remaining identifiers/status fields.
                row.pop('iptm');row['global_iptm']=recovered[key][sample];partial_writer.writerow(row);row_counts[split,'published_rows']+=1
                if seed<500005:
                    writer.writerow(row);row_counts[split,'primary_master_rows']+=1
                if row['status']=='scored':row_counts[split,'published_dockq_rows']+=1
                else:row_counts[split,'published_no_native_contact_rows']+=1
        stream.flush();os.fsync(stream.fileno());partial_stream.flush();os.fsync(partial_stream.fileno())
    assert len(seen)==EXPECTED
    for key,pairs in seen.items():
        ident=by_key[key]['input_id'];assert set(pairs)==expected_interfaces[ident] and all(mask==(1<<30)-1 for mask in pairs.values()),key
    # Verify the exact expected join row count from each recovered unique pose.
    calculated=Counter()
    for key,values in recovered.items():calculated[by_key[key]['split']]+=len(values)*len(expected_interfaces[by_key[key]['input_id']])
    assert all(calculated[s]==row_counts[s,'published_rows'] for s in ('train','val'))
    assert all(len(recovered[j['key']])==30 for j in jobs if j['seed']<500005)
    assert row_counts['train','primary_master_rows']==1121700 and row_counts['val','primary_master_rows']==164850
    tmp_partial.replace(OUTPUT_PARTIAL);tmp_output.replace(OUTPUT);tmp_rows.replace(missing_rows);drop_cache(archive);drop_cache(OUTPUT);drop_cache(OUTPUT_PARTIAL)
    def write_counts(filename,columns,items):
        with (D/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');w.writeheader();w.writerows(items)
    write_counts('per_seed_coverage.csv',['split','seed','expected','recovered','missing','full','partial','none'],[dict(split=s,seed=seed,**{k:v[k] for k in ('expected','recovered','missing','full','partial','none')}) for (s,seed),v in sorted(per_seed.items())])
    write_counts('per_input_coverage.csv',['split','input_id','expected','recovered','missing'],[dict(split=s,input_id=i,**v) for (s,i),v in sorted(per_input.items())])
    whole=Counter(s for (s,i),v in per_input.items() if v['recovered']==450)
    summary=dict(source_master=source,output=dict(path=str(OUTPUT),sha256=digest(OUTPUT),bytes=OUTPUT.stat().st_size),
        output_with_partial=dict(path=str(OUTPUT_PARTIAL),sha256=digest(OUTPUT_PARTIAL),bytes=OUTPUT_PARTIAL.stat().st_size),
        primary_master=dict(seeds=list(range(500000,500005)),inputs=2499,unique_poses=374850,interface_rows=1286550,score_column='global_iptm'),
        coverage={s:dict(expected_poses=coverage[s,'expected'],recovered_poses=coverage[s,'recovered'],missing_poses=coverage[s,'expected']-coverage[s,'recovered'],full_seeds=coverage[s,'full'],partial_seeds=coverage[s,'partial'],empty_seeds=coverage[s,'none'],all_450_inputs=whole[s],poses_without_native_dockq=missing_native[s],missing_dockq_interface_rows=row_native_missing[s],**{k:v for (ss,k),v in row_counts.items() if ss==s}) for s in ('train','val')},
        backend_coverage={f'{s}:{b}':dict(v) for (s,b),v in backend_counts.items()},missing_reasons=dict(reasons),remaining_trunk_status_per_pose=dict(trunk_counts),provenance_counts=dict(provenance_counts),validation_error_poses=errors,
        reports={p.name:dict(path=str(p),sha256=digest(p)) for p in (D/'missing_global_iptm.csv',D/'recovered_global_iptm_provenance.csv.gz',D/'missing_dockq_rows.csv.gz',D/'per_seed_coverage.csv',D/'per_input_coverage.csv')})
    atomic(D/'summary.json',summary)
    atomic(P/'master_csv_contract.json',dict(primary_master=dict(path=str(OUTPUT),score_column='global_iptm',seeds=list(range(500000,500005)),unique_poses=374850),
        additional_verified_poses=dict(path=str(OUTPUT_PARTIAL),score_column='global_iptm',unique_poses=382090,partial_seeds=True),
        historical_master=dict(path=str(SOURCE),score_column='iptm',score_definition='chain_pair_iptm (interface-specific, deprecated for global iPTM ranking)',use_for_global_ranking=False),
        historical_archive=dict(path=str(archive),sha256=source['sha256'],score_column='iptm',score_definition='chain_pair_iptm (interface-specific)',use_for_global_ranking=False)))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
