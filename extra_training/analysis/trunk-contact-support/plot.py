"""Plot individual scores, show the number of defined poses, and summarize by seed."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE, GRAY, RED = "#11679b", "#a9b5bf", "#cc6047"


def spread(xs, ys, ax, diameter):
    """Separate dots horizontally without changing their values on the y axis."""
    dx, dy = ax.transData.transform((1, 1)) - ax.transData.transform((0, 0))
    gap = diameter * ax.figure.dpi / 72
    offsets = []
    for y in ys:
        near = [(x, (y-old)*dy) for x, old in zip(offsets, ys) if abs(y-old)*dy < gap]
        candidates = [0.]
        for x, delta in near:
            step = np.sqrt(max(0., gap**2 - delta**2))
            candidates.extend([x-step, x+step])
        offsets.append(next(v for v in sorted(candidates, key=lambda v: (abs(v), v))
                            if all((v-x)**2 + delta**2 >= gap**2 - 1e-5 for x, delta in near)))
    arr = np.asarray(offsets)
    return xs + (arr - (arr.max()+arr.min())/2)/dx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cb-10", action="store_true", help="Plot matched 10.125 Å Cβ contacts.")
    mode.add_argument("--deeprank-contacts", action="store_true", help="Plot archived graph contacts.")
    args = parser.parse_args()
    graph = args.deeprank_contacts
    directory = HERE / "deeprank-contacts" if graph else HERE
    if args.cb_10:
        directory = HERE / "cb-10.125"
    df = pd.read_csv(directory / "scores.csv")
    if args.cb_10:
        assert df.cutoff_angstrom.eq(10.125).all()
    assert len(df) == 300 and df.trunk_contact_support.isna().equals(df.contacts.eq(0))
    fig, axes = plt.subplots(2, 1, figsize=(13.8, 8.1), dpi=140, sharey=True)
    fig.subplots_adjust(left=.080, right=.984, top=.817, bottom=.093, hspace=.49)
    heading = ("How strongly does the trunk support DeepRank’s contacts?" if graph else
               "How strongly does the trunk support the contacts each pose makes?")
    if args.cb_10:
        heading = "Did the trunk expect the residue pairs that came within 10 Å?"
    fig.text(.08,.96,heading,
             size=18, weight="semibold", color="#203342")
    subtitle = ("Each dot is one pose. Each touching residue pair gets one vote. Counts show poses with a contact on the named interface."
                if graph else "One dot per scorable pose. Counts below each interface show how many of its 15 poses have a contact within 5.125 Å.")
    if args.cb_10:
        subtitle = "One dot per pose. Pose contacts and trunk probabilities both use Cβ distances ≤ 10.125 Å (Cα for glycine)."
    fig.text(.08,.92,subtitle,
             size=10.5, color="#374b59")
    handles=[Line2D([], [], marker="o", ls="", color=c, label=l, markersize=6) for c,l in
             [(RED,"DockQ < 0.23"),(GRAY,"DockQ 0.23 to < 0.80"),(BLUE,"DockQ ≥ 0.80")]]
    handles.append(Line2D([], [], marker="o", ls="", markerfacecolor="none", color="#182631", label="Highest ipTM", markersize=8))
    fig.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(.075,.907),
               ncol=4, fontsize=9.5, handletextpad=.25, columnspacing=1.8)
    summary=[]
    for ax,(cohort,part) in zip(axes,df.groupby("cohort",sort=False)):
        title="Diverse DockQ" if cohort=="Diverse DockQ" else "All 15 poses have high DockQ"
        ax.set_title(title,loc="left",weight="semibold",fontsize=12,color="#203342")
        ax.set(xlim=(-.57,9.57),ylim=(-.04,1.045),ylabel="Mean trunk contact probability")
        if graph:
            ax.set(ylim=(-.006,.205), ylabel="Mean trunk probability\nof distance ≤ 5.125 Å")
            ax.set_yticks([0,.05,.10,.15,.20])
        else:
            ax.set_yticks([0,.25,.50,.75,1.00])
        ax.grid(axis="y", color="#e5eaec",linewidth=.8); ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        for side in ["bottom","left"]: ax.spines[side].set_color("#b3bdc5")
        ax.tick_params(length=0,pad=5,colors="#203342")
        fig.canvas.draw()
        labels=[]
        for col,((site,seed),g) in enumerate(part.groupby(["interface","seed"],sort=False)):
            v=g.dropna(subset=["trunk_contact_support"]).sort_values(["trunk_contact_support","pose"])
            pick=g.loc[g.iptm.idxmax()]
            median=v.trunk_contact_support.median() if len(v) else np.nan
            summary.append(dict(cohort=cohort,interface=site,seed=seed,defined=len(v),zero_contacts=len(g)-len(v),
                                median_contacts=g.contacts.median(),median_support=median,
                                spearman_support_iptm=v.trunk_contact_support.corr(v.iptm,method="spearman") if len(v)>1 else np.nan,
                                iptm_pick_sample=pick.pose,iptm_pick_support=pick.trunk_contact_support))
            labels.append(f"{site}\n{len(v)}/15")
            if v.empty:
                ax.text(col,.5,"No qualifying\ncontacts",ha="center",va="center",size=8,color="#687682")
                continue
            y=v.trunk_contact_support.to_numpy()
            x=spread(col,y,ax,5.6)
            colors=np.select([v.dockq.lt(.23),v.dockq.ge(.80)],[RED,BLUE],default=GRAY)
            ax.scatter(x,y,c=colors,s=24,edgecolor="white",linewidth=.4,zorder=3)
            winner=v.pose.eq(pick.pose).to_numpy()
            ax.scatter(x[winner],y[winner],s=62,edgecolor="#182631",facecolor="none",linewidth=1.05,zorder=4)
        ax.set_xticks(range(10),labels,fontsize=9.4)
    fig.savefig(directory/"contact-support.png",dpi=180,facecolor="white")
    plt.close(fig)
    pd.DataFrame(summary).to_csv(directory/"seed-summary.csv",index=False)


if __name__=="__main__":
    main()
