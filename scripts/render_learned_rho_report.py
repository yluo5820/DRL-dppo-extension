#!/usr/bin/env python3
"""Regenerate the four figures and A4 report. Requires numpy, matplotlib, reportlab and Pillow."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from render_final_report import inline, register_fonts

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/LEARNABLE_TEMPORAL_CORRELATION.md"
DATA = ROOT / "checks/results/learned-rho-square"
FIGURES = DATA / "figures"
PDF = ROOT / "output/pdf/dppo-learnable-temporal-correlation.pdf"
ARMS = ("matched-iid", "fixed-late", "learned-shared", "learned-per-step")
LABELS = ("Independent", "Fixed 0.1", "Learned shared", "Learned per step")
COLORS = ("#606F83", "#BD5F26", "#855095", "#087C78")
NAVY, MUTED, TEAL = "#183754", "#4E6478", COLORS[-1]


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=240, facecolor="white")
    plt.close(fig)


def diagram(height):
    fig, ax = plt.subplots(figsize=(8, height))
    fig.subplots_adjust(left=.005, right=.995, top=.992, bottom=.01)
    ax.set(xlim=(0, 10), ylim=(0, height))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, color, edge="none"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.045",
                                facecolor=color, edgecolor=edge, linewidth=.8))


def label(ax, x, y, s, size=10, color=NAVY, weight="normal", align="left"):
    ax.text(x, y, s, fontsize=size, va="center", ha=align, color=color, weight=weight)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, shrinkA=1, shrinkB=1))


def method():
    fig, ax = diagram(4.2)
    label(ax, .12, 3.98, "Reverse diffusion", 13, weight="bold")
    label(ax, .12, 3.64, "Initial latent", 9)
    for x,w,color,title in [(1.72,3.12,"#E8EDF2","t = 19 … 10  ·  frozen"),
                             (5.3,3.12,"#D8EFEB","t = 9 … 0  ·  fine-tuned")]:
        box(ax, x, 3.41, w, .43, color)
        label(ax, x+w/2, 3.62, title, 10, weight="bold", align="center")
    for x1,x2 in [(1.29,1.68),(4.88,5.25),(8.47,8.88)]:
        arrow(ax,x1,3.63,x2,3.63)
    label(ax, 8.94, 3.63, "4 actions", 10)
    ax.plot([.12,9.85],[3.12,3.12],color="#CCD7DE",lw=.8)
    label(ax, .12, 2.87, "One fine-tuned transition", 13, weight="bold")
    label(ax, .12, 2.49, "Action position h", 10, weight="bold")
    for h,x in enumerate([2.75,4.55,6.35,8.15],1):
        box(ax,x,2.24,.98,.51,"#E5F3F1",TEAL)
        label(ax,x+.49,2.49,rf"$\epsilon_{h}$",16,TEAL,align="center")
        if h<4:
            arrow(ax,x+1.02,2.49,x+1.75,2.49)
            label(ax,x+1.39,2.70,r"$\rho_t$",10,TEAL,align="center")
    label(ax,.12,1.92,r"$\epsilon_1=z_1$     $\epsilon_h=\rho_t\,\epsilon_{h-1}+\sqrt{1-\rho_t^2}\,z_h$",
          13)
    label(ax,.12,1.58,"Draw fresh independent z for each action coordinate, reverse step and chunk.",10,MUTED)
    for x,fill,title,equation in [
        (.12,"#E8F3F1","Sample the rollout",r"$x_{t-1}=\mu_\theta+\sigma_t\,\epsilon$"),
        (5.04,"#EAF0F7","Score the stored transition",r"$r=\exp[(\log p_{new}-\log p_{old})/28]$")]:
        box(ax,x,.12,4.77,1.08,fill)
        label(ax,x+.23,.88,title,11,weight="bold")
        label(ax,x+.23,.47,equation,12)
    save(fig,"method.png")


def design():
    fig,ax=diagram(3.95)
    label(ax,.12,3.71,"Policy",11,weight="bold")
    label(ax,5.4,3.71,"Fine-tuned DDPM timestep",11,weight="bold",align="center")
    label(ax,9.35,3.71,"Learned",10,weight="bold",align="center")
    xs=np.linspace(2.46,8.42,10)
    for i,x in enumerate(xs):
        label(ax,x,3.39,str(9-i),9,MUTED,align="center")
    for idx,(name,c,count) in enumerate(zip(LABELS,COLORS,[0,0,1,10])):
        y=2.89-idx*.68
        label(ax,.12,y,name,10,c,"bold")
        if count==1:
            box(ax,xs[0]-.28,y-.20,xs[-1]-xs[0]+.56,.40,"#F3EDF6",c)
            label(ax,np.mean(xs),y,r"One shared $\rho$ across ten transitions",11,c,align="center")
        else:
            for i,x in enumerate(xs):
                box(ax,x-.27,y-.20,.54,.40,"#F5F7F9",c)
                symbol={0:"0",1:"0.1",3:rf"$\rho_{{{9-i}}}$"}.get(idx)
                label(ax,x,y,symbol,10,c,align="center")
        label(ax,9.35,y,str(count),12,c,"bold","center")
    ax.plot([.12,9.77],[.46,.46],color="#CCD7DE",lw=.8)
    label(ax,.12,.22,"Earlier timesteps (19 … 10) use independent noise for every policy.",10,MUTED)
    save(fig,"experiment-design.png")


def axis_style(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#9EACB7")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DEE6EC",lw=.7)
    ax.tick_params(colors=MUTED,labelsize=9)


def performance(runs,baseline):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.1,4.25),gridspec_kw={"width_ratios":[1,1.10]})
    fig.subplots_adjust(left=.086,right=.99,top=.86,bottom=.25,wspace=.34)
    for i,(arm,c,name) in enumerate(zip(ARMS,COLORS,LABELS)):
        records=runs[arm]
        curve=np.array([[p["success"] for p in r["learning_curve"]] for r in records])
        x=np.array([p["env_steps"] for p in records[0]["learning_curve"]])/1e6
        a.plot(x,100*curve.mean(0),label=name,c=c,marker=("s","^","D","o")[i],lw=1.8,ms=4)
        scores=[100*r["paired_success_rate_500"] for r in records]
        for j,score in enumerate(scores):
            b.scatter(i+(j-1)*.17,score,marker=("o","^","s")[j],s=32,
                      color=c,edgecolor="white",linewidth=.6,zorder=3)
        b.plot([i-.27,i+.27],[np.mean(scores)]*2,color=c,lw=2.6)
    a.set(title="A   Learning curve",xlabel="Training interactions (millions)",ylabel="Success (%)",
          xticks=x,xticklabels=["0","0.72","1.44","2.16"],ylim=(35,80))
    a.legend(loc="upper left",frameon=False,fontsize=8)
    b.set(title="B   Final 500-episode audit",ylabel="Success (%)",ylim=(65,84),xlim=(-.48,3.48),
          xticks=range(4),xticklabels=["Indep.","Fixed","Shared","Per step"])
    b.axhline(100*baseline,ls="--",color="#68798A",lw=1)
    b.text(.05,.95,f"Original DPPO (dashed)  {baseline:.2%}",transform=b.transAxes,va="top",fontsize=8,color=MUTED)
    handles=[Line2D([],[],marker=m,ls="",color=MUTED,ms=5,label=f"Seed {j}") for j,m in enumerate(("o","^","s"))]
    handles.append(Line2D([],[],color=MUTED,lw=2,label="Mean"))
    b.legend(handles=handles,loc="upper center",bbox_to_anchor=(.50,-.15),ncol=2,frameon=False,fontsize=8)
    for ax in (a,b):
        axis_style(ax)
        ax.set_title(ax.get_title(),loc="center",fontweight="bold",fontsize=12,color=NAVY,pad=12)
    save(fig,"performance.png")


def heatmaps(records):
    histories=np.array([r["rho_by_iteration_and_ddpm_t"] for r in records])
    bound=np.ceil(100*abs(histories).max())/100
    cmap=LinearSegmentedColormap.from_list("correlation",["#245DA2","#F8F8F5","#B95020"])
    fig=plt.figure(figsize=(8.1,4.8))
    gs=fig.add_gridspec(2,4,width_ratios=[1,1,1,.06],height_ratios=[1.1,1],left=.1,
                        right=.925,bottom=.105,top=.91,wspace=.25,hspace=.64)
    for s,hist in enumerate(histories):
        ax=fig.add_subplot(gs[0,s])
        img=ax.imshow(hist.T,origin="lower",aspect="auto",interpolation="nearest",
                      cmap=cmap,vmin=-bound,vmax=bound)
        ax.set(title=f"Seed {s}",xticks=[0,10,20,30],yticks=[0,3,6,9])
        ax.tick_params(labelsize=8)
        if s==0:
            ax.set_ylabel("DDPM timestep")
        if s==1:
            ax.set_xlabel("Training iteration")
    bar=fig.colorbar(img,cax=fig.add_subplot(gs[0,3]),ticks=[-bound,0,bound])
    bar.ax.set_title(r"$\rho$",size=10)
    bar.ax.tick_params(labelsize=8)
    ax=fig.add_subplot(gs[1,:3])
    for s,(hist,c,style) in enumerate(zip(histories,["#245DA2","#AD562C","#007C78"],["-","--","-."])):
        ax.plot(hist[:,0],color=c,ls=style,lw=1.9,label=f"Seed {s}")
        ax.text(30.4,hist[-1,0],f"{hist[-1,0]:+.4f}",fontsize=9,color=c,va="center")
    ax.set(xlim=(0,34),ylim=(-.052,.005),xticks=[0,10,20,30],xlabel="Training iteration",
           ylabel=r"Final-step $\rho_0$")
    ax.legend(frameon=False,ncol=3,fontsize=8,loc="lower left")
    axis_style(ax)
    save(fig,"learned-rho.png")


def report(runs):
    register_fonts()
    text=SOURCE.read_text()
    # Keep the editable Markdown table and plots synchronized with the run data.
    for arm,name in zip(ARMS,LABELS):
        records=runs[arm]
        scores=[r["paired_success_rate_500"] for r in records]
        values=[name, *(f"{x:.1%}" for x in scores), f"{np.mean(scores):.2%}",
                f"{np.mean([r['normalized_success_auc'] for r in records]):.2%}",
                f"{np.mean([r['paired_mean_return_500'] for r in records]):.2f}"]
        if "| " + " | ".join(values) + " |" not in text:
            raise ValueError(f"Update the Markdown results row for {name}")
    def style(name,font,size,leading,**options):
        return ParagraphStyle(name,fontName=font,fontSize=size,leading=leading,
                              textColor=colors.HexColor(options.pop("ink",NAVY)),**options)
    styles={
        "title":style("title","Report-Bold",21,25.5,spaceAfter=8),
        "heading":style("heading","Report-Bold",15,18,spaceBefore=6,spaceAfter=7),
        "body":style("body","Report",10.1,14.2,ink="#263746",spaceAfter=8),
        "caption":style("caption","Report",9,12.5,ink=MUTED,spaceAfter=11),
        "meta":style("meta","Report",9,13,ink=MUTED,spaceAfter=10),
        "cell":style("cell","Report",9,12,ink="#263746"),
    }
    def para(s,kind):
        # Local source links stay navigable in Markdown. For a portable PDF
        # give external references live links and show local references by name.
        s=re.sub(r"\[([^\]]+)\]\(\.\./[^)]+\)",r"\1",s)
        formatted = inline(s).replace("ₜ", "<sub>t</sub>").replace("₀", "<sub>0</sub>")
        return Paragraph(formatted,styles[kind])

    w,h=A4
    frame_width=w-96
    story=[]
    lines=iter(text.splitlines())
    for line in lines:
        if not line:
            continue
        if line=="<!-- pagebreak -->":
            story.append(PageBreak())
        elif line.startswith("# "):
            story.append(para(line[2:],"title"))
        elif line.startswith("## "):
            story.append(para(line[3:],"heading"))
        elif line.startswith("!["):
            path=(SOURCE.parent/re.fullmatch(r"!\[.*\]\((.+)\)",line)[1]).resolve()
            picture=Image(str(path))
            picture.drawHeight*=frame_width/picture.drawWidth
            picture.drawWidth=frame_width
            story.extend([Spacer(1,6),picture,Spacer(1,6)])
        elif line.startswith("|"):
            cells=[]
            for row in [line, *collect_table_rows(lines)]:
                vals=[v.strip() for v in row.strip("|").split("|")]
                if all(re.fullmatch("-+",v) for v in vals):
                    continue
                cells.append([para(v if cells else f"**{v}**","cell") for v in vals])
            fractions=[.24,.76] if len(cells[0])==2 else [.201,.114,.114,.114,.131,.123,.103]
            table=Table(cells,colWidths=[frame_width*f for f in fractions],hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E5EEF4")),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F2F6F8")]),
                ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
                ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),3)]))
            story.extend([table,Spacer(1,12)])
        else:
            kind="caption" if line.startswith("Figure ") else "body"
            if line.startswith("Final course-project"):
                kind="meta"
            story.append(para(line,kind))

    def frame(canvas,doc):
        canvas.setFont("Report",8)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(48,h-29,"DPPO / Learnable temporal correlation")
        canvas.drawRightString(w-48,h-29,"Final course-project report")
        canvas.setStrokeColor(colors.HexColor("#C8D4DD"))
        canvas.line(48,35,w-48,35)
        canvas.drawString(48,22,"Robomimic Square  /  December 8, 2026")
        canvas.drawRightString(w-48,22,str(doc.page))

    PDF.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=42,rightMargin=42,
                          topMargin=48,bottomMargin=46,title=text.splitlines()[0][2:],
                          author="DRL course project",subject="Learned temporal covariance in DPPO")
    doc.build(story,onFirstPage=frame,onLaterPages=frame)


def collect_table_rows(lines):
    for line in lines:
        if not line:
            break
        if not line.startswith("|"):
            raise ValueError("Separate Markdown tables from the next paragraph with a blank line")
        yield line


def main():
    data=json.loads((DATA/"results.json").read_text())
    runs={arm:sorted((r for r in data["runs"] if r["arm"]==arm),key=lambda r:r["seed"])
          for arm in ARMS}
    for records in runs.values():
        assert [r["seed"] for r in records]==[0,1,2]
        for r in records:
            assert r["episodes"]==500 and r["successes"]/500==r["paired_success_rate_500"]
            curve=r["learning_curve"]
            x=np.array([p["env_steps"] for p in curve])
            y=np.array([p["success"] for p in curve])
            assert x.tolist()==[0,720000,1440000,2160000]
            assert np.isclose(np.sum(np.diff(x)*(y[1:]+y[:-1])/2)/x[-1],r["normalized_success_auc"])
            assert np.shape(r["rho_by_iteration_and_ddpm_t"])==(31,10)
    FIGURES.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":NAVY,
                         "axes.labelcolor":NAVY,"axes.titlecolor":NAVY,"axes.titleweight":"bold"})
    method()
    design()
    performance(runs,data["baseline_reference"]["mean_final_success"])
    heatmaps(runs["learned-per-step"])
    report(runs)
    print(PDF)


if __name__=="__main__":
    main()
