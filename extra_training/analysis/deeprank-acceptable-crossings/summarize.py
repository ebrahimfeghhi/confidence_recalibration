"""Summarize threshold crossings, paired comparisons, structure uncertainty, and diagnostics."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
INPUTS = OUT / "inputs"
ROUTES=['diffusion','seeds']
COLORS=['#276790','#BD652C']


def estimates(frame,label):
    # Cluster all draws, interfaces and both routes from one structure together.
    table=frame.groupby(['structure','route']).hit.agg(['size','sum']).unstack(fill_value=0)
    n=table['size'][ROUTES].to_numpy()
    h=table['sum'][ROUTES].to_numpy()
    rng=np.random.default_rng(1419)
    idx=rng.integers(len(table),size=(4000,len(table)))
    boot=h[idx].sum(axis=1)/n[idx].sum(axis=1)
    rates=h.sum(axis=0)/n.sum(axis=0)
    lo,hi=np.quantile(boot[:,1]-boot[:,0],[.025,.975])
    return dict(comparison=label,structures=len(table),interfaces=frame.interface.nunique(),
                diffusion_draws=n[:,0].sum(),seed_draws=n[:,1].sum(),diffusion_rate=rates[0],
                seed_rate=rates[1],difference=rates[1]-rates[0],ci_lower=lo,ci_upper=hi)


def paired_analysis(a):
    cols=['structure','interface','draw']
    b=a.pivot(index=cols,columns='route',values=['n_good','mean_good_q','mean_bad_q','oracle_q','hit']).dropna()
    b=b.astype(float)
    count=b.n_good.diffusion==b.n_good.seeds
    good_gap=(b.mean_good_q.diffusion-b.mean_good_q.seeds).abs()
    bad_gap=(b.mean_bad_q.diffusion-b.mean_bad_q.seeds).abs()
    masks={'Both routes cross':np.ones(len(b),dtype=bool),'Same acceptable count':count,
           'Same count and similar good DockQ':count & (good_gap<=.05),
           'Also similar bad DockQ':count & (good_gap<=.05)&(bad_gap<=.03),
           'Tighter good DockQ match':count&(good_gap<=.025),
           'Wider good DockQ match':count&(good_gap<=.10),
           'Similar oracle instead':count&((b.oracle_q.diffusion-b.oracle_q.seeds).abs()<=.05),
           'Matched with 2+ acceptable':count&(good_gap<=.05)&(b.n_good.diffusion>=2)}
    rows=[estimates(a,'All crossings')]
    for label, mask in masks.items():
        df=b.loc[mask,'hit'].stack().rename('hit').reset_index()
        rows.append(estimates(df,label))
    return pd.DataFrame(rows)


def other_interface(a):
    maps=pd.read_csv(INPUTS / 'graph-map.csv')
    multi=set(pd.read_csv(INPUTS / 'multiple-antigen-interfaces.csv').interface)
    maps=maps[~maps.interface.isin(multi)]
    pairs=maps.merge(maps,on=['folder','graph'],suffixes=('','_other'))
    pairs=pairs[pairs.interface.ne(pairs.interface_other)]
    pairs=pairs[~pairs.interface.duplicated(keep=False)]
    x=a.merge(pairs[['interface','interface_other']],on='interface',validate='many_to_one')
    data=pd.read_csv(INPUTS / 'poses.csv.gz',usecols=['interface','seed','pose','dockq','deeprank_dockq'])
    for name in ['good','bad']:
        x=x.merge(data.rename(columns={'interface':'interface_other','pose':name+'_pose','seed':name+'_seed',
                    'dockq':'other_'+name+'_q','deeprank_dockq':'other_'+name+'_score'}),
                  on=['interface_other',name+'_pose',name+'_seed'],how='left',validate='many_to_one')
        x=x[np.isclose(x['other_'+name+'_score'],x[name+'_score'],rtol=1e-8,atol=1e-6)]
    x['other_prefers_bad']=x.other_bad_q>x.other_good_q
    x['other_only_bad_acceptable']=(x.other_bad_q>=.23)&(x.other_good_q<.23)
    x['other_bad_acceptable']=x.other_bad_q>=.23
    return x.groupby(['route','hit']).agg(draws=('hit','size'),interfaces=('interface','nunique'),
                            other_prefers_bad=('other_prefers_bad','mean'),
                            other_only_bad_acceptable=('other_only_bad_acceptable','mean'),
                            other_bad_acceptable=('other_bad_acceptable','mean')).reset_index()


def contacts():
    features=pd.read_csv(OUT/'interventions.csv')
    panel=pd.read_csv(OUT/'panel.csv')
    keys=['structure','interface','route','hit','good_seed','good_pose','bad_seed','bad_pose']
    detail=panel.merge(features,on=keys,validate='one_to_one')
    print('replay status',detail.status.value_counts().head().to_dict())
    detail=detail[detail.status.eq('ok')].copy()
    rows=[]
    for (route,hit),g in detail.groupby(['route','hit']):
        r=dict(route=route,initial_hit=hit,cases=len(g),structures=g.structure.nunique(),
               median_contact_overlap=g.contact_jaccard.median(),median_epitope_overlap=g.epitope_jaccard.median(),
               median_paratope_overlap=g.paratope_jaccard.median(),zero_overlap=g.shared_contacts.eq(0).mean())
        for m in ['area','vdw','joint']:
            r[m+'_whole_pool_flips']=(g[m+'_hit']!=hit).sum()
            r[m+'_pair_flips']=(g[m+'_pair_good_wins']!=hit).sum()
        for col in ['contacts','area','mean_area','max_vdw','mean_vdw','clashes']:
            r['good_greater_'+col]=(g['good_'+col]>g['bad_'+col]).mean()
            r['good_equal_'+col]=(g['good_'+col]==g['bad_'+col]).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def plot(df,bycount):
    fig,(a,b)=plt.subplots(1,2,figsize=(9.6,4.4),gridspec_kw={'width_ratios':[1,1.3]})
    fig.subplots_adjust(left=.08,right=.98,top=.81,bottom=.22,wspace=.35)
    x=np.arange(2)
    for r,route in enumerate(ROUTES):
        vals=df.set_index('comparison').loc[['All crossings','Same count and similar good DockQ'],['diffusion_rate','seed_rate'][r]].to_numpy()*100
        bars=a.bar(x+(r-.5)*.32,vals,.30,color=COLORS[r],label=['15 poses, one seed','15 seeds, one pose each'][r])
        for bar,y in zip(bars,vals):
            a.text(bar.get_x()+bar.get_width()/2,y+1,f'{y:.1f}%',ha='center',fontsize=9)
        g=bycount[bycount.route.eq(route)]
        b.plot(g.n_good,g.hit_rate*100,'-o',color=COLORS[r],lw=1.8,ms=3)
    a.set(xticks=x,xticklabels=['All crossings','Matched pools'],ylim=(0,62),ylabel='DeepRank selects an acceptable pose (%)')
    a.set_title('A   When an acceptable pose appears',loc='left',fontsize=10.5,weight='bold')
    b.plot(np.arange(1,15),100*np.arange(1,15)/15,color='.55',ls=':',label='Random pick')
    b.set(xticks=[1,3,5,7,9,11,14],xlabel='Acceptable poses among 15 candidates',ylim=(0,104))
    b.set_title('B   How many acceptable choices are there?',loc='left',fontsize=10.5,weight='bold')
    for ax in [a,b]:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
        ax.set_axisbelow(True)
    h1,l1=a.get_legend_handles_labels();h2,l2=b.get_legend_handles_labels()
    fig.legend(h1+h2,l1+l2,loc='upper center',bbox_to_anchor=(.50,.985),frameon=False,ncol=3)
    fig.text(.08,.048,'Matched pools share the exact starting pose and acceptable count; mean DockQ of acceptable poses differs by at most 0.05.',fontsize=8,color='#40454a')
    fig.savefig(OUT/'crossings.png',dpi=190,facecolor='white');plt.close(fig)


def main():
    a=pd.read_csv(OUT/'crossing-draws.csv.gz')
    t=pd.read_csv(OUT/'per-interface.csv')
    d=pd.read_csv(OUT/'diffusion-crossing-seeds.csv')
    assert not a.duplicated(['interface','draw','route']).any()
    assert ((a.good_q>=.23)&(a.bad_q<.23)&(a.q_start<.23)&(a.oracle_q>=a.good_q)&a.n_good.between(1,14)).all()
    assert (a.hit==(a.best_good_rank==1)).all()
    assert (t.all_acceptable_picks==t.draws-t.starts_below+t.hits-t.acceptable_start_lost).all()
    a['chance']=a.n_good/15
    exact=d[d.paired_cohort].set_index(['interface','seed'])
    x=a[a.route.eq('diffusion')].merge(exact[['n_acceptable','selected_q']],left_on=['interface','start_seed'],
                                        right_index=True,validate='many_to_one')
    assert (x.n_good.eq(x.n_acceptable)&x.hit.eq(x.selected_q>=.23)).all()
    assert len(x)==a.route.eq('diffusion').sum()
    saved=pd.read_csv(INPUTS / 'poses.csv.gz',usecols=['interface','seed','pose','dockq'])
    start=x[['interface','start_seed','start_pose','q_start']].drop_duplicates()
    check=start.merge(saved, left_on=['interface','start_seed','start_pose'],
                      right_on=['interface','seed','pose'],validate='one_to_one')
    assert len(check)==len(start) and np.allclose(check.q_start,check.dockq)
    g=a.groupby(['route','n_good'])
    counts=g.agg(hit_rate=('hit','mean'),draws=('hit','size'),n_interfaces=('interface','nunique'),
                 random=('chance','mean'),mean_oracle=('oracle_q','mean')).reset_index()
    counts.to_csv(OUT/'by-acceptable-count.csv',index=False)
    df=paired_analysis(a);df.to_csv(OUT/'paired-comparisons.csv',index=False)
    a.groupby(['route','hit']).agg(draws=('draw','size'),median_count=('n_good','median'),
               median_rank=('best_good_rank','median'),mean_good_beats_start=('good_beats_start','mean'),
               median_positive_quality=('mean_good_q','median'),median_oracle=('oracle_q','median'),
               median_negative_quality=('mean_bad_q','median')).to_csv(OUT/'hits-and-misses.csv')
    a.groupby('route')[['n_good','chance','oracle_q','mean_good_q','mean_bad_q','pair_accuracy','good_beats_start','oracle_beats_start','score_tie']].mean().to_csv(OUT/'pool-characteristics.csv')
    a[a.route.eq('seeds')].groupby(['structure','interface','start_seed']).agg(
        crossed_draws=('draw','size'),hits=('hit','sum'),hit_rate=('hit','mean'),mean_oracle=('oracle_q','mean'),
        mean_n_good=('n_good','mean')).reset_index().to_csv(OUT/'seed-expansion-by-starting-seed.csv',index=False)
    other_interface(a).to_csv(OUT/'other-interface-check.csv',index=False)
    plot(df,counts)
    print(t.groupby('route')[['draws','starts_below','crossings','hits','acceptable_start_lost','strict_hits','strict_crossings']].sum())
    print(df.round(4).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--features',action='store_true')
    if parser.parse_args().features:
        table=contacts();table.to_csv(OUT/'feature-summary.csv',index=False);print(table.to_string(index=False))
    else:
        main()
