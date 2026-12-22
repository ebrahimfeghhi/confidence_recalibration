"""Validate actual identical-copy swapping and missing-contact behavior on saved poses."""
import pathlib,tempfile,gemmi
from reference_free_agreement import model_groups,score_poses,read_original,initialize,atomic,D

initialize()
job=next(g for g in model_groups() if g['input_id']=='msa_052de8e0ef023f262afcb604')
group=next(g for g in job['ab_groups']+job['ag_groups'] if len(g)==3)
swap={group[0]:group[1],group[1]:group[0]}
with tempfile.TemporaryDirectory(dir='/dev/shm') as temp:
    p=pathlib.Path(temp);paths=read_original(job['rows'][0],p);original=None
    for path in paths:
        if score_poses([path,path],job['ab_groups'],job['ag_groups'])['mean']>.99:original=path;break
    assert original is not None
    doc=gemmi.cif.read_file(str(original));atoms=doc.sole_block().find('_atom_site.',['label_asym_id','auth_asym_id'])
    for atom in atoms:
        for i in range(2):
            old=gemmi.cif.as_string(atom[i]);atom[i]=swap.get(old,old)
    swapped=p/'swapped.cif';doc.write_file(str(swapped))
    result=score_poses([original,swapped],job['ab_groups'],job['ag_groups']);assert result['mean']>.999
    doc=gemmi.cif.read_file(str(original));antigens={c for group in job['ag_groups'] for c in group}
    atoms=doc.sole_block().find('_atom_site.',['label_asym_id','Cartn_x'])
    for atom in atoms:
        if gemmi.cif.as_string(atom[0]) in antigens:atom[1]=f'{float(atom[1])+1000:.3f}'
    empty=p/'no-contact.cif';doc.write_file(str(empty))
    zero=score_poses([original,empty],job['ab_groups'],job['ag_groups'])
    assert zero['mean']==0 and zero['empty_poses']==1
    atomic(D/'geometry_pilot_verified.json',dict(input_id=job['input_id'],swapped_chain_agreement=result,missing_contact_agreement=zero))
