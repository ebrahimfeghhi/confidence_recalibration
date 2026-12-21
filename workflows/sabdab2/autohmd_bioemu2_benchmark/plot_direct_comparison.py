"""Four-panel published AutoHMD comparison and within-complex direct preference."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(metrics,output):
    rows=[r for r in csv.DictReader(metrics.open()) if r['mask']=='all_atom'];rows.sort(key=lambda r:int(r['lag_ns']));x=[int(r['lag_ns']) for r in rows]
    f,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,key,title,ref in zip(axes.flat,['auroc','balanced_accuracy','mcc','paired_accuracy'],['AUROC','LOCO balanced accuracy','LOCO MCC','Within-complex preference'],[.933,.9,.8,None]):
        y=[float(r[key]) for r in rows];lo=[float(r[key+'_low']) for r in rows];hi=[float(r[key+'_high']) for r in rows]
        ax.plot(x,y,marker='o',color='#126DAB',linewidth=2.2,label='BioEmu2 direct');ax.fill_between(x,lo,hi,color='#126DAB',alpha=.13,label='95% complex bootstrap CI');ax.axhline(0 if key=='mcc' else .5,color='#777777',ls=':',linewidth=1,label='Chance')
        if ref is not None:ax.axhline(ref,color='#D4762E',ls='--',linewidth=1.6,label='Published AutoHMD mean iRMSD')
        ax.set_xscale('log');ax.set_xticks(x,[str(v) for v in x]);ax.set_xlabel('Direct propagation lag (ns)');ax.set_title(title,fontweight='bold');ax.set_ylim((-.4,1.01) if key=='mcc' else (.3,1.02));ax.grid(axis='y',alpha=.19);ax.spines[['top','right']].set_visible(False)
        if key!='mcc':ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        if key=='paired_accuracy':
            n=int(rows[-1]['n_complexes']);ax.annotate(f'{round(n*y[-1])}/{n}',(x[-1],y[-1]),xytext=(-6,10),textcoords='offset points',ha='right',fontweight='bold',color='#126DAB')
    axes[0,0].legend(frameon=False,fontsize=8,loc='lower left');f.suptitle(f'AutoHMD benchmark · {rows[0]["n_complexes"]} paired complexes · 3 direct replicas per pose',fontsize=15,fontweight='bold');f.savefig(output,dpi=220,facecolor='white');plt.close(f)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('metrics',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args();plot(args.metrics,args.output)
