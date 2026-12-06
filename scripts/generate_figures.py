"""Generate Figure 3–5 from the stored CIC-IDS2017 results. No retraining.

Run from repository root:
    python scripts/generate_figures.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogFormatterMathtext

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Serif", "font.size":9,
    "pdf.fonttype":42, "ps.fonttype":42, "figure.facecolor":"white", "axes.facecolor":"white"})


def save(fig, stem):
    for suffix in ("png", "pdf"):
        dest = OUT / f"{stem}.{suffix}"
        fig.savefig(dest, dpi=350 if suffix=="png" else None,
                    bbox_inches="tight", pad_inches=0.10)
        print("Saved", dest.relative_to(ROOT))
    plt.close(fig)


def figure3():
    data = pd.read_csv(DATA/"all_binary_experiments.csv").set_index("protocol")
    keys = ["random_split", "cross_day", "feature_ablation"]
    values = [float(data.loc[k,"roc_auc"]) for k in keys]
    fig,ax = plt.subplots(figsize=(5.5,3.7))
    bars=ax.bar(range(3), values, width=.58, color=["#2277ba","#dd3535","#2ca02c"])
    ax.set_xticks(range(3),["Random split\n(group-disjoint)","Cross-day\n(combined shift)","Feature\nablation"])
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0,1.12)
    ax.set_title("Binary Classification Performance (AUC)", fontsize=10, weight="bold")
    ax.grid(axis="y",ls="--",alpha=.3)
    ax.set_axisbelow(True)
    for rect,v in zip(bars,values):
        ax.text(rect.get_x()+rect.get_width()/2,v+.02,f"{v:.4f}",ha="center",fontsize=9,weight="bold")
    fig.tight_layout()
    save(fig,"Fig3_Binary_AUC")


def figure4():
    df=pd.read_csv(DATA/"leave_one_attack_out.csv")
    assert len(df)==14 and df["roc_auc"].between(0,1).all()
    df=df.sort_values("roc_auc",ascending=True).reset_index(drop=True)
    labs=[str(s).replace("�","-").replace("Web Attack - ","Web ") for s in df["held_out_attack"]]
    vals=df["roc_auc"].to_numpy()
    fig,ax=plt.subplots(figsize=(8.0,5.2))
    y=np.arange(len(vals))
    ax.barh(y,vals,height=.75,color=["#d95b50" if v<.85 else "#2e86b8" for v in vals])
    ax.set_yticks(y,labs,fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0,1.04)
    ax.set_xticks(np.linspace(0,1,6))
    ax.set_xlabel("Held-out attack ROC-AUC")
    ax.set_title("Leave-One-Attack-Out Performance",fontsize=11,weight="bold")
    ax.grid(axis="x",ls="--",lw=.5,alpha=.3)
    ax.set_axisbelow(True)
    for i,v in enumerate(vals):
        if v>=.95:
            ax.text(v-.012,i,f"{v:.3f}",va="center",ha="right",color="white",fontsize=8,weight="bold")
        else:
            ax.text(v+.006,i,f"{v:.3f}",va="center",ha="left",fontsize=8)
    fig.tight_layout()
    save(fig,"Fig4_Unseen_Attack_AUC")


def figure5():
    cm=pd.read_csv(DATA/"multiclass_confusion_matrix.csv",index_col=0)
    arr=cm.to_numpy(dtype=int)
    assert arr.shape==(12,12) and arr.sum()==570738
    assert abs(np.trace(arr)/arr.sum()-0.9335386814965886)<1e-10
    pretty=["BENIGN","Bot","DDoS","GoldenEye","Hulk","SlowHTTP","slowloris",
            "FTP","PortScan","SSH","Web-Brute","Web-XSS"]
    masked=np.ma.masked_equal(arr,0)
    cmap=plt.get_cmap("Blues").copy();cmap.set_bad("white")
    fig,ax=plt.subplots(figsize=(9.6,7.1))
    im=ax.imshow(masked,cmap=cmap,norm=LogNorm(vmin=1,vmax=float(arr.max())),interpolation="nearest")
    ax.set_title("Multi-class Confusion Matrix",fontsize=11,weight="bold")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(12),pretty,rotation=55,ha="right",fontsize=8)
    ax.set_yticks(range(12),pretty,fontsize=8)
    ax.set_xticks(np.arange(-.5,12,1),minor=True)
    ax.set_yticks(np.arange(-.5,12,1),minor=True)
    ax.grid(which="minor",color="#e3eaf0",linewidth=.4)
    ax.tick_params(which="minor",bottom=False,left=False)
    for (i,j),v in np.ndenumerate(arr):
        if v:
            ax.text(j,i,str(v),ha="center",va="center",fontsize=6.7,
                    color="white" if v >= 35000 else "black")
    cb=fig.colorbar(im,ax=ax,fraction=.041,pad=.025,format=LogFormatterMathtext())
    cb.set_label("Number of events (log scale)")
    fig.tight_layout()
    save(fig,"Fig5_Confusion_Matrix")

if __name__=="__main__":
    figure3(); figure4(); figure5()
    print("Figures generated from recorded CSV files.")
