"""Independent CPU integrity audit of the frozen score labels and matched manifest."""
import argparse
from decimal import Decimal
import csv
import gzip
import hashlib
import json
from pathlib import Path

from match_rounds import match


def audit(directory,private):
    snapshot=json.loads((private/'snapshot.json').read_text()); manifest=json.loads((directory/'cohort_manifest.json').read_text())
    source=json.loads((private/'candidates.json').read_text());checks=json.loads((directory/'cohort_checks.json').read_text())
    excluded={(x['complex_signature'],x['group']) for x in checks['preparation_exceptions']}
    matching,stats=match(source['candidate_options'],excluded,source['seed'])
    assert len(manifest['rounds'])==len(matching)
    targets={};flat=[];signatures=set();input_ids=set()
    for index,(round_,matched) in enumerate(zip(manifest['rounds'],matching),1):
        assert round_['round_id']==index
        assert Decimal(str(round_['absolute_gap_difference']))==abs(Decimal(str(round_['gap_A']))-Decimal(str(round_['gap_B'])))
        for g,selected in zip(('A','B'),matched):
            p=round_[g];assert p['group']==g and p['complex_signature']==selected['complex_signature'] and p['input_id']==selected['input_id']
            assert p['complex_signature'] not in signatures and p['input_id'] not in input_ids
            signatures.add(p['complex_signature']);input_ids.add(p['input_id'])
            assert p['gap_milli']>=300 and p['acceptable']['dockq']>=.23>p['incorrect']['dockq']
            assert (Decimal(str(p['acceptable']['dockq']))-Decimal(str(p['incorrect']['dockq'])))*1000==p['gap_milli']
            assert (p['acceptable']['iptm']<p['incorrect']['iptm']) if g=='A' else (p['acceptable']['iptm']>p['incorrect']['iptm'])
            assert p['primary_mask_ready'] and p['local_msa_api']=='passed' and p['coordinate_checks']=='passed'
            for label in ('acceptable','incorrect'):
                pose=p[label];assert pose['required_atoms_missing']==0 and pose['max_mapping_error_angstrom']<.0005
                key=(p['input_id'],p['reference_instance'],pose['seed'],pose['sample_id'],tuple(p['reference_pair']))
                assert key not in targets;targets[key]=(tuple(p['model_pair']),pose)
                flat.append({'round_id':index,'group':g,'input_id':p['input_id'],'reference_instance':p['reference_instance'],
                             'complex_signature':p['complex_signature'],'reference_chain1':p['reference_pair'][0],'reference_chain2':p['reference_pair'][1],
                             'model_chain1':p['model_pair'][0],'model_chain2':p['model_pair'][1],'tokens':p['tokens'],'bioemu_atoms':p['bioemu_atoms'],
                             'pose_type':label,'seed':pose['seed'],'sample_id':pose['sample_id'],'dockq':pose['dockq'],'iptm':pose['iptm'],
                             'dockq_gap':p['gap_milli']/1000,'matched_gap_difference':round_['absolute_gap_difference'],
                             'iptm_rank':pose['iptm_rank'],'dockq_rank':pose['dockq_rank'],'rank_pool_size':p['rank_pool_size'],
                             'mapping_method':pose['mapping_method'],'pose_archive':pose['pose_archive'],'pose_member':pose['pose_member'],
                             'archive_sha256':pose['archive_sha256'],'coordinate_sha256':pose['coordinate_sha256'],'shared_CA_count':p['common_union_mask_count']})
    assert len(targets)==2*len(input_ids)
    path=private/snapshot['snapshot_file']
    with gzip.open(path,'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==snapshot['snapshot_sha256_uncompressed_csv']
    observed=set();rows=0
    with gzip.open(path,'rt',newline='') as handle:
        for row in csv.DictReader(handle):
            rows+=1
            assert row['split']=='train'
            ref=(row['ref_chain1'],row['ref_chain2']);model=(row['model_chain1'],row['model_chain2'])
            if ref[0]>ref[1]:ref=ref[::-1];model=model[::-1]
            key=(row['input_id'],row['instance'],int(row['seed']),int(row['sample_id']),ref)
            if key not in targets:continue
            expected_model,pose=targets[key]
            assert key not in observed and model==expected_model and row['status']=='scored'
            assert float(row['dockq'])==pose['dockq'] and float(row['iptm'])==pose['iptm']
            assert row['pose_archive']==pose['pose_archive'] and row['pose_member']==pose['pose_member'] and row['mapping_method']==pose['mapping_method']
            observed.add(key)
    assert rows==snapshot['train_rows'] and observed==targets.keys()
    with (directory/'cohort_manifest.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=flat[0].keys(),lineterminator="\n");writer.writeheader();writer.writerows(flat)
    # Reproducible metadata without local machine-specific inode or directory details.
    snapshot.pop('source_inode',None)
    (directory/'snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    print(json.dumps({'snapshot_hash_and_row_count':'passed','snapshot_selected_rows_exactly_matched':len(observed),
                       'deterministic_rematch':'passed','matching_objective_milli':stats['objective_milli'],
                       'distinct_model_inputs':len(input_ids),'distinct_sequence_complexes':len(signatures),
                       'all_cutoffs_chain_mapping_and_CPU_checks':'passed','csv_rows':len(flat)},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('private',type=Path);a=p.parse_args();audit(a.directory,a.private)
