"""Compute policy diagnostics from saved input-level score and label grids."""
import numpy as np
from reports import correlation


def summarize(labels, ids, base, corrected, y):
    keep=np.isfinite(y).all((1,2))
    ids=np.asarray(ids)[keep]
    base,corrected,y=base[keep],corrected[keep],y[keep]
    values=[]
    for key in ids:
        with np.load(labels/f"{key}.npz",allow_pickle=False) as row:
            values.append(row["threshold"])
    hit=np.stack(values).transpose(0,2,3,1)
    out={}
    for name,width in (("pooled",150),("within",30)):
        old,new=base.reshape(-1,width),corrected.reshape(-1,width)
        quality=y.reshape(-1,width)
        thresholds=hit.reshape(-1,width,2)
        old_pick,new_pick=old.argmax(1),new.argmax(1)
        row=np.arange(len(old_pick))
        diff=quality[row,new_pick]-quality[row,old_pick]
        cut_diff=thresholds[row,new_pick,0]-thresholds[row,old_pick,0]
        changed=old_pick!=new_pick
        report=dict(decisions=len(old_pick),changed=int(changed.sum()),
                    better=int((diff>0).sum()),worse=int((diff<0).sum()),
                    tied_with_changed_pick=int((changed & (diff==0)).sum()),
                    summed_dockq_gains=float(diff[diff>0].sum()),
                    summed_dockq_losses=float(-diff[diff<0].sum()),
                    rescue_weight=float(cut_diff[cut_diff>0].sum()),
                    loss_weight=float(-cut_diff[cut_diff<0].sum()),
                    rescue_decisions=int((cut_diff>0).sum()),loss_decisions=int((cut_diff<0).sum()),
                    shipped_undefined_spearman=int(np.isnan(correlation(old,quality)).sum()),
                    corrected_undefined_spearman=int(np.isnan(correlation(new,quality)).sum()),
                    random_gt23=float(thresholds[:,:,0].mean()),
                    random_gt49=float(thresholds[:,:,1].mean()),
                    oracle_gt23=float(thresholds[:,:,0].max(1).mean()),
                    oracle_gt49=float(thresholds[:,:,1].max(1).mean()))
        if width==150:
            cross=(old_pick//30)!=(new_pick//30)
            report.update(cross_seed_switches=int(cross.sum()),
                          same_seed_switches=int((changed & ~cross).sum()))
        out[name]=report
    return out
