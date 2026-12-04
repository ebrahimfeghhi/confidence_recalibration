"""Figure 2B: the paired gain from fifteen versus one pose at each seed count."""
import argparse
from pathlib import Path

from figure2_iptm_15poses import HERE, METRICS, compute
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def plot(df, sites, structures):
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "font.size":7.3,"pdf.fonttype":42,"axes.linewidth":.55})
    fig, axes = plt.subplots(2,3,figsize=(7.25,4.75))
    fig.subplots_adjust(left=.085,right=.985,top=.81,bottom=.16,wspace=.41,hspace=.86)
    titles = ["Mean DockQ", "Acceptable or better (DockQ ≥ 0.23)", "Medium or better (DockQ ≥ 0.49)"]
    top_limits = [(.38,.73),(.50,.96),(.39,.81)]
    for row, (panel, letter, heading) in enumerate([
        ("2A", "a", "Seed scaling with one pose per seed"),
        ("2B", "b", "Gain from 15 versus 1 pose per seed"),
    ]):
        pos = [.959,.482][row]
        fig.text(.015,pos,letter,fontsize=12,weight="bold",va="center")
        fig.text(.084,pos,heading,fontsize=8.8,weight="bold",va="center")
        for col, metric in enumerate(METRICS):
            ax = axes[row,col]
            if row==0:
                ax.set_title(titles[col], loc="left", fontsize=7.1, pad=5)
                ax.set_ylim(top_limits[col])
                if col:
                    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            else:
                ax.axhline(0,color="#858585",lw=.65)
                ax.set_ylabel(["Change in mean DockQ","Change in acceptable (pp)",
                               "Change in medium+ (pp)"][col],fontsize=7.1)
            for label,color,style in [("Oracle","#595959","--"),("ipTM-selected","#17618A","-")]:
                s = df[df.panel.eq(panel) & df.metric.eq(metric) & df.selector.eq(label)].sort_values("count")
                factor = 100 if row and col else 1
                x=s["count"].to_numpy()
                y,lo,hi=(s[c].to_numpy()*factor for c in ["mean","draw_p025","draw_p975"])
                ax.fill_between(x,lo,hi,color=color,alpha=.16,lw=0)
                ax.plot(x,y,color=color,linestyle=style,lw=1.45,label=label)
                gain=y[-1] if row else (y[-1]-y[0])*(100 if col else 1)
                ax.annotate(f"{gain:+.1f} pp" if col else f"{gain:+.3f}",(15,hi[-1]),
                            xytext=(0,3),textcoords="offset points",ha="right",va="bottom",color=color,fontsize=7.2)
            ax.set(xlabel="Number of seeds",xlim=(1,15.15),xticks=[1,5,10,15])
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["left","bottom"]].set_color("#505050")
            ax.tick_params(length=2.2,width=.55,pad=2.3,labelsize=6.8)
            ax.xaxis.labelpad=2
    # Identical gain scales for the two success rates.
    gains=df[df.panel.eq("2B")]
    for columns, factor, step in [([0],1,.05),([1,2],100,5)]:
        vals=gains[gains.metric.isin([METRICS[k] for k in columns])]
        low=min(0, vals.draw_p025.min()*factor)
        high=vals.draw_p975.max()*factor
        for col in columns:
            ax=axes[1,col]
            ax.set_ylim(low-.14*step,high+.55*step)
            ax.set_yticks(np.arange(np.ceil(low/step)*step,high+.2*step,step))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles[::-1],labels[::-1],loc="center right",bbox_to_anchor=(.998,.959),ncol=2,
               frameon=False,fontsize=7.1,handlelength=2.2)
    fig.text(.085,.065,f"SAbDab2, {sites:,} interfaces across {structures} structures. Bands span the middle 95% of 300 paired draws.",fontsize=6.8)
    fig.text(.085,.03,"End labels show the seed gain in a and the extra-pose gain at 15 seeds in b.  pp = percentage points.",fontsize=6.8)
    for ext in ["png","pdf"]:
        fig.savefig(HERE/f"figure2_iptm_paired15.{ext}",dpi=330,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master",type=Path)
    df,sites,structures=compute(parser.parse_args().master,paired_gain=True)
    df.to_csv(HERE/"figure2_iptm_paired15.csv",index=False)
    plot(df,sites,structures)
