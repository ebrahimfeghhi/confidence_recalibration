"""Four absolute quality curves, with the 15-pose minus 1-pose gaps at 15 seeds."""
import argparse
from pathlib import Path

from figure2_iptm_15poses import HERE, METRICS, compute
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


def plot(data, sites, structures, selected_label="ipTM-selected", stem="figure2", axes=None):
    """Draw the three curves panels. Standalone unless `axes` hands in three axes to draw on,
    in which case the caller owns the figure, its legend and its caption, and gets the handles."""
    plt.rcParams.update({"font.sans-serif":["Arial","DejaVu Sans"],"font.size":8,
                         "pdf.fonttype":42,"axes.linewidth":.6})
    embedded = axes is not None
    if not embedded:
        fig, axes = plt.subplots(1,3,figsize=(9.4,3.05))
        fig.subplots_adjust(left=.06,right=.932,top=.73,bottom=.24,wspace=.48)
    titles = ["Mean DockQ","Acceptable or better (DockQ ≥ 0.23)","Medium or better (DockQ ≥ 0.49)"]
    colors = {"Oracle":"#62656A", selected_label:"#155B89"}
    dashed=(0,(3.1,2.1))
    for col,(ax,metric) in enumerate(zip(axes,METRICS)):
        ax.set_title(titles[col],loc="left",fontsize=9,pad=8)
        for selector,color in colors.items():
            end={}
            for nposes,style in [(15,"-"),(1,dashed)]:
                d=data.query("metric == @metric and selector == @selector and poses_per_seed == @nposes").sort_values("seeds")
                x,y,lo,hi=(d[c].to_numpy() for c in ["seeds","mean","draw_p025","draw_p975"])
                ax.fill_between(x,lo,hi,color=color,alpha=.10,lw=0,zorder=0)
                line,=ax.plot(x,y,color=color,ls=style,lw=1.6,zorder=3 if nposes==1 else 2)
                if nposes==1:
                    line.set_path_effects([pe.Stroke(linewidth=2.15,foreground="white"),pe.Normal()])
                end[nposes]=y[-1]
            gap=end[15]-end[1]
            ax.plot([15.13,15.45,15.45,15.13],[end[1],end[1],end[15],end[15]],
                    lw=.85,color=color,clip_on=False)
            ax.text(15.68,(end[1]+end[15])/2,f"{gap:+.3f}" if col==0 else f"{100*gap:+.1f} pp",
                    color=color,ha="left",va="center",fontsize=8,clip_on=False)
        ax.set(xlabel="Number of seeds",xlim=(1,15),xticks=[1,5,10,15])
        if col:
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(width=.6,length=2.5,pad=3)
    handles=[Line2D([],[],lw=1.8,color=colors[s],ls=style,label=f"{s}, {n} {'pose' if n==1 else 'poses'}")
             for s in ["Oracle",selected_label] for n,style in [(1,dashed),(15,"-")]]
    if embedded:
        return handles
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.99,1.0),ncol=4,frameon=False,
               handlelength=2.6,columnspacing=1.2,fontsize=8)
    fig.text(.06,.94,"Seed scaling",weight="bold",fontsize=11)
    fig.text(.06,.055,f"SAbDab2, {sites:,} interfaces across {structures} structures. Bands span the middle 95% of 300 draws. "
             "Brackets show the gain from 1 to 15 poses at 15 seeds (pp = percentage points).",fontsize=7.1)
    for ext in ["png","pdf"]:
        fig.savefig(HERE/f"{stem}.{ext}",dpi=300,facecolor="white")
    plt.close(fig)
    return handles


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master",type=Path)
    parser.add_argument("--selector",choices=["iptm","deeprank"],default="iptm")
    args=parser.parse_args()
    score_column,label,stem = ("iptm","ipTM-selected","figure2") if args.selector=="iptm" else (
        "deeprank_dockq","DeepRank-selected","figure2_deeprank_15poses")
    df,sites,structures=compute(args.master, all_poses_by_seed=True, score_column=score_column)
    df=df.rename(columns={"panel":"poses_per_seed","count":"seeds"})
    df.poses_per_seed=df.poses_per_seed.map({"2A":1,"2B":15})
    df.to_csv(HERE/f"{stem}_values.csv",index=False)
    plot(df,sites,structures,label,stem)
    print(f"{sites} interfaces, {structures} structures")
