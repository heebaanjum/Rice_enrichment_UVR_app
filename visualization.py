# ============================================================
# visualization.py
# plotnine (ggplot2) with matplotlib fallback
# + pyvis network
# ============================================================
import io, warnings
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable

# ── Try plotnine ─────────────────────────────────────────────
try:
    from plotnine import (
        ggplot, aes, geom_col, geom_point, coord_flip,
        scale_fill_manual, scale_fill_gradient2,
        scale_size_continuous, scale_x_continuous,
        scale_y_continuous, theme_bw, theme,
        element_text, element_line, element_rect, element_blank,
        labs, guide_colorbar, guide_legend,
    )
    _PN = True
except Exception as e:
    print(f"[viz] plotnine not available: {e}. Using matplotlib.")
    _PN = False

# ── Colours ──────────────────────────────────────────────────
BP_COLOR  = "#2166ac"
MF_COLOR  = "#d6604d"
CC_COLOR  = "#b8860b"
SIG_RED   = "#b2182b"
NSIG_GREY = "#bbbbbb"
ONT_COLORS = {"BP": BP_COLOR, "MF": MF_COLOR, "CC": CC_COLOR}
BWR = LinearSegmentedColormap.from_list(
    "bwr", ["#2166ac","#92c5de","#f7f7f7","#f4a582","#b2182b"], N=256)

# ── Shared helpers ────────────────────────────────────────────
def _t(s, n=50):
    s = str(s)
    return s if len(s) <= n else s[:n-1] + "…"

def _h(n, per=0.40, lo=4.5, hi=22.0):
    return max(lo, min(hi, n * per + 1.8))

def _cat(df, col):
    df[col] = pd.Categorical(df[col], categories=df[col].tolist(), ordered=True)
    return df

def _png_mpl(fig, dpi):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi,
                bbox_inches="tight", facecolor="white")
    plt.close(fig); buf.seek(0); return buf.read()

def _png_pn(p, w, h, dpi):
    buf = io.BytesIO()
    p.save(buf, format="png", dpi=dpi,
           width=w, height=h, units="in", verbose=False)
    buf.seek(0); return buf.read()

def _to_tiff(png, dpi=300):
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(png))
        buf = io.BytesIO()
        img.save(buf, format="TIFF", compression="tiff_lzw", dpi=(dpi,dpi))
        buf.seek(0); return buf.read()
    except Exception: return b""

def _to_pdf(png, dpi=300):
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(png)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PDF", resolution=dpi)
        buf.seek(0); return buf.read()
    except Exception: return b""

# ── plotnine theme ────────────────────────────────────────────
def _pn_theme(fs, w, h):
    return (
        theme_bw() +
        theme(
            plot_title        = element_text(size=fs+4, face="bold", colour="black", ha="center"),
            axis_text         = element_text(size=fs,   face="bold", colour="black"),
            axis_text_x       = element_text(size=fs,   face="bold", colour="black"),
            axis_text_y       = element_text(size=fs,   face="bold", colour="black"),
            axis_title_x      = element_text(size=fs+1, face="bold", colour="black"),
            axis_title_y      = element_text(size=fs+1, face="bold", colour="black"),
            legend_text       = element_text(size=fs-1, face="bold", colour="black"),
            legend_title      = element_text(size=fs,   face="bold", colour="black"),
            legend_background = element_rect(fill="white", colour="#333333", size=0.7),
            legend_key        = element_rect(fill="white", colour="white"),
            panel_border      = element_rect(colour="#333333", fill=None, size=1.2),
            panel_grid_major_x= element_line(colour="#eeeeee", size=0.6),
            panel_grid_major_y= element_blank(),
            panel_grid_minor  = element_blank(),
            figure_size       = (w, h),
        )
    )

# ── matplotlib theme ──────────────────────────────────────────
def _mpl_theme(ax, fs):
    ax.set_facecolor("white"); ax.figure.patch.set_facecolor("white")
    for sp in ["left","bottom"]:
        ax.spines[sp].set_color("#333333"); ax.spines[sp].set_linewidth(1.2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=fs, colors="#111111", width=1.0, length=4)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.7, zorder=0)
    ax.grid(axis="y", visible=False)
    for lb in ax.get_xticklabels() + ax.get_yticklabels():
        lb.set_color("#111111"); lb.set_fontweight("bold")

# ============================================================
# 1. BAR CHART – sig=colour, not-sig=grey
# ============================================================
def plot_bar(df, title="", color=SIG_RED, font_size=12,
             width=10, height=None, dpi=150):
    if df is None or df.empty: return b""
    df = df.copy()
    df["GO_Term"]     = df["GO_Term"].apply(lambda x: _t(x, 52))
    df["p_adjust"]    = df["p_adjust"].astype(float)
    df["Rich_Factor"] = df["Rich_Factor"].astype(float)
    df["Gene_Count"]  = df["Gene_Count"].astype(int)
    df = df.sort_values("Rich_Factor", ascending=True).reset_index(drop=True)
    n = len(df); h = height or _h(n)
    xmax = df["Rich_Factor"].max() * 1.18

    if _PN:
        try:
            df["Sig"] = df["p_adjust"].apply(
                lambda x: "Significant" if x <= 0.05 else "Not Significant")
            df = _cat(df, "GO_Term")
            p = (
                ggplot(df, aes(x="GO_Term", y="Rich_Factor", fill="Sig"))
                + geom_col(color="#333333", size=0.4)
                + coord_flip()
                + scale_fill_manual(
                    values={"Significant": color, "Not Significant": NSIG_GREY},
                    name="Significance")
                + scale_y_continuous(limits=(0, xmax))
                + labs(title=title, x="", y="Rich Factor (k/K)")
                + _pn_theme(font_size, width, h)
            )
            return _png_pn(p, width, h, dpi)
        except Exception as e:
            print(f"[bar plotnine failed]: {e}")

    # matplotlib fallback
    fig, ax = plt.subplots(figsize=(width, h), dpi=dpi)
    colors = [color if float(p) <= 0.05 else NSIG_GREY for p in df["p_adjust"]]
    xv = df["Rich_Factor"].values
    ax.barh(df["GO_Term"].tolist(), xv, color=colors,
            edgecolor="#333333", linewidth=0.7, height=0.7, zorder=3)
    for i, (v, cnt) in enumerate(zip(xv, df["Gene_Count"])):
        ax.text(v + xmax*0.015, i, str(cnt), va="center", ha="left",
                fontsize=font_size-2, fontweight="bold", color="#111111")
    _mpl_theme(ax, font_size)
    ax.set_xlabel("Rich Factor (k/K)", fontsize=font_size+1, fontweight="bold", color="#111111")
    ax.set_title(title, fontsize=font_size+3, fontweight="bold", pad=10, color="#111111")
    ax.set_xlim(0, xmax)
    ax.legend(handles=[
        mpatches.Patch(facecolor=color,    edgecolor="#333", label="FDR ≤ 0.05"),
        mpatches.Patch(facecolor=NSIG_GREY, edgecolor="#333", label="FDR > 0.05"),
    ], fontsize=font_size-2, frameon=True, edgecolor="#333333",
       facecolor="white", loc="lower right")
    plt.tight_layout(pad=1.2)
    return _png_mpl(fig, dpi)

# ============================================================
# 2. BAR CHART – ontology colours (BP/MF/CC)
# ============================================================
def plot_bar_ontology(df, title="", font_size=12,
                      width=10, height=None, dpi=150):
    if df is None or df.empty: return b""
    if "ontology" not in df.columns:
        return plot_bar(df, title=title, font_size=font_size,
                        width=width, height=height, dpi=dpi)
    df = df.copy()
    df["GO_Term"]     = df["GO_Term"].apply(lambda x: _t(x, 52))
    df["ontology"]    = df["ontology"].fillna("unknown").astype(str)
    df["Rich_Factor"] = df["Rich_Factor"].astype(float)
    df["Gene_Count"]  = df["Gene_Count"].astype(int)
    df["_o"] = df["ontology"].map({"BP":0,"MF":1,"CC":2}).fillna(3)
    df = df.sort_values(["_o","Rich_Factor"], ascending=[True,True]).reset_index(drop=True)
    n = len(df); h = height or _h(n)
    present   = [o for o in ["BP","MF","CC"] if o in df["ontology"].values]
    clr_vals  = {o: ONT_COLORS[o] for o in present}
    ont_label = {"BP":"Biological process","MF":"Molecular function","CC":"Cellular component"}
    xmax = df["Rich_Factor"].max() * 1.18

    if _PN:
        try:
            df = _cat(df, "GO_Term")
            p = (
                ggplot(df, aes(x="GO_Term", y="Rich_Factor", fill="ontology"))
                + geom_col(color="#333333", size=0.4)
                + coord_flip()
                + scale_fill_manual(
                    values=clr_vals,
                    labels={o: ont_label.get(o,o) for o in present},
                    name="Ontology")
                + scale_y_continuous(limits=(0, xmax))
                + labs(title=title, x="", y="k/K (Rich Factor)")
                + _pn_theme(font_size, width, h)
            )
            return _png_pn(p, width, h, dpi)
        except Exception as e:
            print(f"[bar_ont plotnine failed]: {e}")

    # matplotlib fallback
    fig, ax = plt.subplots(figsize=(width, h), dpi=dpi)
    colors = [ONT_COLORS.get(str(o),"#888") for o in df["ontology"]]
    xv = df["Rich_Factor"].values
    ax.barh(df["GO_Term"].tolist(), xv, color=colors,
            edgecolor="#333333", linewidth=0.7, height=0.7, zorder=3)
    for i,(v,cnt) in enumerate(zip(xv,df["Gene_Count"])):
        ax.text(v+xmax*0.015, i, str(cnt), va="center", ha="left",
                fontsize=font_size-2, fontweight="bold", color="#111111")
    _mpl_theme(ax, font_size)
    ax.set_xlabel("k/K (Rich Factor)", fontsize=font_size+1, fontweight="bold", color="#111111")
    ax.set_title(title, fontsize=font_size+3, fontweight="bold", pad=10, color="#111111")
    ax.set_xlim(0, xmax)
    ax.legend(handles=[
        mpatches.Patch(facecolor=ONT_COLORS[o], edgecolor="#333",
                       label=ont_label.get(o,o)) for o in present],
        fontsize=font_size-2, frameon=True, edgecolor="#333333",
        facecolor="white", loc="lower right")
    plt.tight_layout(pad=1.2)
    return _png_mpl(fig, dpi)

# ============================================================
# 3. DOT PLOT – Rich Factor bubble chart
# ============================================================
def plot_dotplot(df, title="", font_size=12,
                 width=9, height=None, dpi=150):
    if df is None or df.empty: return b""
    df = df.copy()
    df["GO_Term"]     = df["GO_Term"].apply(lambda x: _t(x, 50))
    df["neg_log10"]   = -np.log10(df["p_adjust"].clip(lower=1e-300).astype(float))
    df["Gene_Count"]  = df["Gene_Count"].astype(float)
    df["Rich_Factor"] = df["Rich_Factor"].astype(float)
    df = df.sort_values("Rich_Factor", ascending=True).reset_index(drop=True)
    n    = len(df); h = height or _h(n, per=0.50, lo=5.5)
    vmin = float(df["neg_log10"].min()); vmax = float(df["neg_log10"].max())
    if abs(vmax-vmin) < 0.5: vmin = max(0.0,vmin-0.5); vmax = vmax+0.5
    mid  = (vmin+vmax)/2
    gc_min = int(df["Gene_Count"].min()); gc_max = int(df["Gene_Count"].max())
    breaks = sorted({gc_min, int((gc_min+gc_max)//2), gc_max})

    if _PN:
        try:
            df = _cat(df, "GO_Term")
            p = (
                ggplot(df, aes(x="Rich_Factor", y="GO_Term",
                               fill="neg_log10", size="Gene_Count"))
                + geom_point(shape="o", color="#111111", stroke=0.8)
                + scale_fill_gradient2(
                    low="#2166ac", mid="#f7f7f7", high="#b2182b",
                    midpoint=mid, limits=(vmin, vmax),
                    name="-log10(FDR)", guide=guide_colorbar())
                + scale_size_continuous(
                    range=(3, 12), breaks=breaks, name="Gene Number",
                    guide=guide_legend(
                        override_aes={"fill":"#444444","color":"#111111"}))
                + scale_x_continuous(limits=(0, float(df["Rich_Factor"].max())*1.12))
                + labs(title=title, x="Rich Factor (k/K)", y="Description")
                + _pn_theme(font_size, width, h)
            )
            return _png_pn(p, width, h, dpi)
        except Exception as e:
            print(f"[dot plotnine failed]: {e}")

    # matplotlib fallback
    fig, ax = plt.subplots(figsize=(width, h), dpi=dpi)
    norm  = Normalize(vmin=vmin, vmax=vmax)
    mgc   = max(df["Gene_Count"].max(), 1)
    sizes = 60 + (df["Gene_Count"]/mgc)*300
    ax.scatter(df["Rich_Factor"], df["GO_Term"].tolist(),
               c=df["neg_log10"], cmap=BWR, s=sizes, norm=norm,
               edgecolors="#111111", linewidths=0.9, zorder=3)
    cb = fig.colorbar(ScalarMappable(norm=norm,cmap=BWR),
                      ax=ax, shrink=0.45, pad=0.02, aspect=16)
    cb.set_label("-log10(FDR)", fontsize=font_size, fontweight="bold",
                 color="#111111", rotation=270, labelpad=14)
    cb.ax.tick_params(labelsize=font_size-2, colors="#111111")
    cb.outline.set_edgecolor("#333333")
    for sv in breaks:
        sz = 60+(sv/mgc)*300
        ax.scatter([],[],s=sz,facecolors="#555",edgecolors="#111",
                   linewidths=0.9,label=str(sv))
    leg = ax.legend(title="Gene Number", fontsize=font_size-2,
                    title_fontsize=font_size-1, frameon=True,
                    edgecolor="#333333", facecolor="white", loc="lower right")
    leg.get_title().set_fontweight("bold")
    _mpl_theme(ax, font_size)
    ax.set_xlabel("Rich Factor (k/K)", fontsize=font_size+1, fontweight="bold", color="#111111")
    ax.set_ylabel("Description",       fontsize=font_size+1, fontweight="bold", color="#111111")
    ax.set_title(title, fontsize=font_size+3, fontweight="bold", pad=10, color="#111111")
    ax.set_xlim(0, df["Rich_Factor"].max()*1.12)
    plt.tight_layout(pad=1.5)
    return _png_mpl(fig, dpi)

# ============================================================
# 4. NETWORK – pyvis Cytoscape-style interactive
# ============================================================
def plot_network_cytoscape(df, query_genes, title="",
                           max_terms=15, max_genes_per_term=30,
                           height_px=620):
    if df is None or df.empty or "geneID" not in df.columns:
        st.info("No data for network."); return
    try:
        from pyvis.network import Network
    except ImportError:
        st.warning("Install pyvis: `pip install pyvis`"); return

    top = df.nsmallest(max_terms, "p_adjust").copy()
    top["neg_log10"] = -np.log10(top["p_adjust"].clip(lower=1e-300).astype(float))
    vmin = float(top["neg_log10"].min()); vmax = float(top["neg_log10"].max())
    if vmax == vmin: vmax = vmin+1

    def _c(v):
        t = (v-vmin)/(vmax-vmin)
        if t < 0.5:
            t2=t*2; r=int(33+(247-33)*t2); g=int(102+(247-102)*t2); b=int(172+(247-172)*t2)
        else:
            t2=(t-0.5)*2; r=int(247+(178-247)*t2); g=int(247+(24-247)*t2); b=int(247+(43-247)*t2)
        return f"#{r:02x}{g:02x}{b:02x}"

    gc_max = float(top["Gene_Count"].max())
    net = Network(height=f"{height_px}px", width="100%",
                  bgcolor="white", font_color="#111111",
                  notebook=False, directed=False)
    net.barnes_hut(gravity=-8000, central_gravity=0.3,
                   spring_length=130, spring_strength=0.05, damping=0.09)
    at, ag = set(), set()
    for _, row in top.iterrows():
        tn = _t(str(row["GO_Term"]), 35); clr = _c(float(row["neg_log10"]))
        sz = 18+(float(row["Gene_Count"])/gc_max)*32
        if tn not in at:
            net.add_node(tn, label=tn,
                color={"background":clr,"border":"#333333",
                       "highlight":{"background":clr,"border":"#000000"}},
                size=sz, shape="dot",
                title=(f"<b>{row['GO_Term']}</b><br>FDR: {row['p_adjust']:.2e}<br>"
                       f"Rich Factor: {row['Rich_Factor']:.4f}<br>"
                       f"Gene Count: {int(row['Gene_Count'])}"),
                font={"size":12,"color":"#111111","bold":True}, borderWidth=2)
            at.add(tn)
        for g in str(row["geneID"]).split("/")[:max_genes_per_term]:
            if not g: continue
            if g not in ag:
                net.add_node(g, label=g,
                    color={"background":"#4393c3","border":"#1a3a6b",
                           "highlight":{"background":"#92c5de","border":"#053061"}},
                    size=7, shape="dot", title=f"<b>{g}</b>",
                    font={"size":9,"color":"#333333"}, borderWidth=1)
                ag.add(g)
            net.add_edge(g, tn, color={"color":"#cccccc","highlight":"#666666"}, width=1.2)

    html = net.generate_html()
    legend = f"""
    <div style="position:absolute;top:10px;left:10px;background:white;
         border:1.5px solid #333;border-radius:8px;padding:12px 16px;
         font-family:Arial,sans-serif;font-size:12px;z-index:999;
         box-shadow:2px 2px 8px rgba(0,0,0,.18)">
      <b style="font-size:13px">{title}</b><br><br>
      <div style="display:flex;align-items:center;gap:6px;margin-bottom:5px">
        <div style="width:12px;height:12px;border-radius:50%;background:#4393c3;border:1.5px solid #1a3a6b"></div><b>Gene</b></div>
      <div style="display:flex;align-items:center;gap:6px;margin-bottom:10px">
        <div style="width:16px;height:16px;border-radius:50%;background:#b2182b;border:1.5px solid #333"></div><b>Enriched Term</b></div>
      <b>-log10(FDR)</b><br>
      <div style="background:linear-gradient(to right,#2166ac,#f7f7f7,#b2182b);
           height:11px;width:120px;border:1px solid #333;border-radius:3px;margin:4px 0"></div>
      <div style="display:flex;justify-content:space-between;width:120px;font-size:10px;font-weight:700">
        <span>{vmin:.1f}</span><span>{vmax:.1f}</span></div>
      <div style="margin-top:7px;font-size:10px;color:#888">Drag &bull; Scroll to zoom</div></div>"""
    html = html.replace("<body>", "<body>"+legend)
    components.html(html, height=height_px+20, scrolling=False)

# ============================================================
# 5. DISPLAY + DOWNLOAD
# ============================================================
def show_fig(img_bytes, key=""):
    if img_bytes:
        st.image(img_bytes, use_column_width=True)

def download_panel(img_bytes, stem, plot_fn=None, plot_kwargs=None):
    if not img_bytes: return
    with st.expander(f"⬇️ Download: **{stem}**", expanded=False):
        c1,c2,c3 = st.columns(3)
        w   = c1.number_input("Width (in)", 4,24,10,1, key=f"w_{stem}")
        h   = c2.number_input("Height (in)",3,20, 7,1, key=f"h_{stem}")
        dpi = c3.slider("DPI", 72,600,300,          key=f"dpi_{stem}")
        png_b = plot_fn(**{**plot_kwargs,"width":w,"height":h,"dpi":dpi}) \
                if plot_fn and plot_kwargs else img_bytes
        tiff_b = _to_tiff(png_b, dpi)
        pdf_b  = _to_pdf(png_b, dpi)
        d1,d2,d3 = st.columns(3)
        d1.download_button("🖼️ PNG",  png_b,  f"{stem}.png", "image/png", key=f"png_{stem}")
        if tiff_b: d2.download_button("🔬 TIFF",tiff_b,f"{stem}.tiff","image/tiff",key=f"tif_{stem}")
        else: d2.caption("pip install Pillow")
        if pdf_b:  d3.download_button("📄 PDF", pdf_b, f"{stem}.pdf","application/pdf",key=f"pdf_{stem}")
        else: d3.caption("pip install Pillow")
