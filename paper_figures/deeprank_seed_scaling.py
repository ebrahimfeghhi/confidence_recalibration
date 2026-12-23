"""Draw the single-pose, DeepRank-selected curves from the Figure 2 results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    data = pd.read_csv(HERE / "figure2_deeprank_15poses_values.csv")
    data = data.query("selector == 'DeepRank-selected' and poses_per_seed == 1")
    panels = [
        ("Mean DockQ", "Mean DockQ", (.43, .56), [.44, .48, .52, .56]),
        ("Acceptable or better", "Acceptable or better (DockQ ≥ 0.23)", (.58, .73), [.60, .64, .68, .72]),
        ("Medium or better", "Medium or better (DockQ ≥ 0.49)", (.46, .63), [.48, .52, .56, .60]),
    ]
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "font.size":8,"pdf.fonttype":42,"axes.linewidth":.6})
    color = "#155B89"
    fig, axes = plt.subplots(1,3,figsize=(8.8,3))
    fig.subplots_adjust(left=.07,right=.986,top=.74,bottom=.255,wspace=.30)
    fig.text(.07,.93,"DeepRank-Ab selection with one pose per seed",fontsize=12,weight="bold")
    for i,(ax,(metric,title,limits,ticks)) in enumerate(zip(axes,panels)):
        series=data.loc[data.metric.eq(metric)].sort_values("seeds")
        assert series.seeds.tolist()==list(range(1,16))
        x,y,lo,hi=(series[c].to_numpy() for c in ["seeds","mean","draw_p025","draw_p975"])
        assert limits[0] < lo.min() and limits[1] > hi.max()
        ax.fill_between(x,lo,hi,color=color,alpha=.14,linewidth=0)
        ax.plot(x,y,color=color,linestyle="--",linewidth=1.8)
        delta=y[-1]-y[0]
        ax.annotate(f"+{delta:.3f}" if i==0 else f"+{100*delta:.1f} pp",
                    (15,hi[-1]),xytext=(0,3),textcoords="offset points",
                    va="bottom",ha="right",color=color,fontsize=8.5)
        ax.set(xlim=(1,15.13),xticks=[1,5,10,15],ylim=limits,yticks=ticks,xlabel="Number of seeds")
        ax.set_title(title,loc="left",fontsize=9,pad=6)
        if i:
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(width=.6,length=2.5,pad=3)
    fig.text(.07,.05,"892 SAbDab2 interfaces. Shading spans the middle 95% of 300 draws. Labels show the gain from 1 to 15 seeds (pp = percentage points).",
             fontsize=7.4,color="#41474C")
    for extension in ["png","pdf"]:
        fig.savefig(HERE/f"deeprank_seed_scaling.{extension}",dpi=300,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
