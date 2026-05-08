# ============================================================
# rice_enrichment_app.py   –   streamlit run rice_enrichment_app.py
# ============================================================
import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
import re, json, warnings, os, logging
warnings.filterwarnings("ignore")
logging.getLogger("numexpr").setLevel(logging.ERROR)

from preprocessing import detect_and_map_ids, get_available_mapman_levels
from enrichment    import (run_go_enrichment, run_kegg_enrichment,
                           run_mapman_enrichment)
from visualization import (plot_bar, plot_bar_ontology, plot_dotplot,
                           plot_network_cytoscape, show_fig, download_panel,
                           BP_COLOR, MF_COLOR, CC_COLOR, SIG_RED)

# ── Page config ──────────────────────────────────────────────
st.set_page_config(page_title="RiceEnrich-UVR", page_icon="🌾",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;
  background:#f5f7fb;color:#1a1a2e;}
.main .block-container{padding-top:1rem;padding-bottom:2rem;max-width:1400px;}
.main{background:#f5f7fb;}
section[data-testid="stSidebar"]{background:#fff;border-right:2px solid #dde0f0;}
section[data-testid="stSidebar"] *{color:#2d2d5e !important;}
div[data-baseweb="tab-list"]{background:#fff;border-bottom:2px solid #dde0f0;padding:0 8px;}
button[data-baseweb="tab"]{font-weight:700!important;font-size:13px!important;
  color:#666699!important;padding:9px 16px!important;border-radius:0!important;
  background:transparent!important;border:none!important;
  border-bottom:3px solid transparent!important;}
button[data-baseweb="tab"][aria-selected="true"]{color:#5c35d4!important;
  border-bottom:3px solid #5c35d4!important;}
.mc{background:#fff;border:1.5px solid #dde0f0;border-radius:12px;
  padding:16px 18px;text-align:center;box-shadow:0 2px 8px rgba(92,53,212,.05);}
.mc .v{font-size:2rem;font-weight:800;}
.mc .l{font-size:.78rem;color:#8888aa;margin-top:3px;font-weight:600;}
.stButton>button{background:linear-gradient(135deg,#5c35d4,#7c53f4);color:#fff;
  border:none;border-radius:10px;font-weight:700;padding:10px 24px;font-size:14px;}
.stButton>button:hover{opacity:.87;}
.card{background:#fff;border-radius:12px;padding:20px;
  box-shadow:0 2px 10px rgba(0,0,0,.05);border:1px solid #e4e7f0;margin-top:8px;}
.warn{background:#fff8e1;border-left:4px solid #f0a500;border-radius:6px;
  padding:10px 14px;color:#7a5000;font-size:.88rem;font-weight:600;margin:5px 0;}
.inf{background:#e8f4fd;border-left:4px solid #2196f3;border-radius:6px;
  padding:10px 14px;color:#0d47a1;font-size:.88rem;font-weight:600;margin:5px 0;}
.stImage>img{border:1.5px solid #dde0f0;border-radius:8px;background:white;}
</style>""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────────
for k, v in dict(mapped_msu=[], mapped_rap=[], unmapped=[],
                 background=None, go_results=None, kegg_results=None,
                 mapman_l1=None, mapman_l2_cache=None,
                 mm_l2_selected=None).items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌾 RiceEnrich-UVR")
    st.caption("*Oryza sativa* Enrichment Analysis")
    st.divider()
    st.markdown("**Thresholds**")
    p_cutoff   = st.slider("p-value cutoff",  0.001, 0.2,  0.05, 0.001, format="%.3f")
    fdr_cutoff = st.slider("FDR cutoff",      0.001, 0.5,  0.05, 0.001, format="%.3f")
    min_genes  = st.slider("Min genes/term",  1, 20, 2)
    max_terms  = st.slider("Max terms shown", 5, 50, 20)
    st.divider()
    st.markdown("**Plot**")
    font_size  = st.slider("Font size", 9, 18, 12)

# ── Helpers ──────────────────────────────────────────────────
def _sig(df, cut):
    if df is None or df.empty: return 0
    for c in ["p_adjust","p.adjust","padj"]:
        if c in df.columns: return int((df[c].astype(float) <= cut).sum())
    return 0

ONT_CLR = {"BP":BP_COLOR,"MF":MF_COLOR,"CC":CC_COLOR,
           "KEGG":"#1a5276","MapMan":"#4a235a","ALL":SIG_RED}

# ── Result panel ─────────────────────────────────────────────
def _panel(df, db, key, fs, max_t, fdr_cut):
    if df is None or df.empty:
        st.markdown(f"<div class='inf'>ℹ️ No {db} results. Run analysis first.</div>",
                    unsafe_allow_html=True); return

    if "ontology" in df.columns:
        df["ontology"] = df["ontology"].fillna("unknown").astype(str).str.strip()

    has_ont = ("ontology" in df.columns
               and df["ontology"].nunique() > 1
               and not df["ontology"].isin(["unknown",""]).all())

    if has_ont:
        onts = sorted([str(o) for o in df["ontology"].unique()
                       if str(o) not in ("nan","unknown","")])
        cnt  = {o: len(df[df["ontology"]==o]) for o in onts}
        opts = [f"All ({len(df)})"] + [f"{o} ({cnt[o]})" for o in onts]
        ca, cb = st.columns([3,4])
        with ca: sel_ont = st.radio("", opts, horizontal=True, key=f"{key}_ont")
        with cb: chart   = st.radio("", ["Rich factor","Bar chart","Network","Table"],
                                    horizontal=True, key=f"{key}_chart")
    else:
        ca, cb = st.columns([2,4])
        with ca: st.markdown(f"**{_sig(df,fdr_cut)} enriched pathways**")
        with cb: chart = st.radio("", ["Rich factor","Bar chart","Network","Table"],
                                  horizontal=True, key=f"{key}_chart")
        sel_ont = "All"

    if has_ont and not sel_ont.startswith("All"):
        oc = sel_ont.split(" ")[0]; sub = df[df["ontology"]==oc].copy()
    else:
        sub = df.copy(); oc = "ALL"

    sig   = sub[sub["p_adjust"].astype(float) <= fdr_cut]
    top_n = (sig if not sig.empty else sub).nsmallest(max_t, "p_adjust")
    clr   = ONT_CLR.get(oc, SIG_RED)

    def_t   = f"{db} Enrichment – {chart}" + (f" ({oc})" if oc!="ALL" else "")
    cust_t  = st.text_input("✏️ Plot title:", value=def_t, key=f"{key}_{oc}_title")

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    if top_n.empty and chart != "Table":
        st.info("No terms to plot. Try increasing FDR cutoff.")
    elif chart == "Rich factor":
        kw  = {"df":top_n,"title":cust_t,"font_size":fs}
        img = plot_dotplot(**kw)
        show_fig(img); download_panel(img, f"{key}_{oc}_rf", plot_dotplot, kw)
    elif chart == "Bar chart":
        if has_ont and sel_ont.startswith("All"):
            kw  = {"df":top_n,"title":cust_t,"font_size":fs}
            img = plot_bar_ontology(**kw)
            download_panel(img, f"{key}_ALL_bar", plot_bar_ontology, kw)
        else:
            kw  = {"df":top_n,"title":cust_t,"color":clr,"font_size":fs}
            img = plot_bar(**kw)
            download_panel(img, f"{key}_{oc}_bar", plot_bar, kw)
        show_fig(img)
    elif chart == "Network":
        all_g = st.session_state.mapped_msu + st.session_state.mapped_rap
        plot_network_cytoscape(top_n, all_g, title=cust_t, max_terms=max_t)
    else:
        disp = [c for c in ["GO_ID","GO_Term","Gene_Count","Total_Genes",
                "Rich_Factor","GeneRatio","BgRatio","pvalue","p_adjust",
                "qvalue","geneID"] if c in sub.columns]
        st.dataframe(sub[disp], use_container_width=True, height=420)
        st.download_button(f"⬇️ {db} CSV", sub[disp].to_csv(index=False),
                           f"{key}.csv","text/csv")
    st.markdown("</div>", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(135deg,#1a1d2e,#2d3561);
     border-radius:12px;padding:18px 28px;margin-bottom:14px;
     display:flex;align-items:center;gap:16px;">
  <div>
    <span style="color:#7c83ff;font-size:1.8rem;font-weight:800;">🌾 RiceEnrich-UVR</span><br>
    <span style="color:#a0a8c8;font-size:0.92rem;">
      Functional Enrichment for <em>Oryza sativa</em></span>
  </div>
</div>""", unsafe_allow_html=True)

tabs = st.tabs(["📥 Input","🔵 GO Enrichment","🟢 KEGG Pathways",
                "🗺️ MapMan","🖼️ Figure Gallery","💾 Export"])

# ============================================================
# TAB 0 – INPUT
# ============================================================
with tabs[0]:
    st.markdown("### Gene List Input")
    c1, c2 = st.columns([1,1], gap="large")
    with c1:
        st.markdown("**Paste gene IDs** (MSU `LOC_Os…` or RAP `Os…`, one per line):")
        gene_text = st.text_area("", height=200, key="gene_paste",
            placeholder="Os01g0104500\nLOC_Os03g01600\n…")
        uploaded = st.file_uploader("Or upload TXT/CSV", type=["txt","csv"])
        bg_opt   = st.radio("Background:",
            ["All annotated rice genes","Upload custom background"], horizontal=True)
        bg_file  = None
        if bg_opt == "Upload custom background":
            bg_file = st.file_uploader("Background list", type=["txt","csv"], key="bg")
    with c2:
        st.markdown("**Quick test:**")
        samples = {
            "Stress genes (RAP)":
                "Os01g0104500\nOs01g0197300\nOs01g0571200\nOs02g0681400\nOs03g0107200\n"
                "Os03g0819800\nOs04g0448900\nOs05g0159500\nOs06g0129200\nOs07g0105600\n"
                "Os08g0157400\nOs09g0439800\nOs10g0391400\nOs11g0143900\nOs12g0134100",
            "Cell division (MSU)":
                "LOC_Os01g09890\nLOC_Os01g11540\nLOC_Os02g09490\nLOC_Os02g11450\n"
                "LOC_Os03g02650\nLOC_Os03g09200\nLOC_Os04g03040\nLOC_Os04g09510\n"
                "LOC_Os05g03040\nLOC_Os05g09510",
        }
        sel = st.selectbox("Load sample:", ["-- none --"] + list(samples.keys()))
        if sel != "-- none --": st.session_state["_sample"] = samples[sel]

        st.markdown("**Reference file status:**")
        from pathlib import Path as _P
        for path, label in [
            ("reference_files/go_TERM2GENE.tsv",        "GO annotations"),
            ("reference_files/kegg_TERM2GENE.tsv",      "KEGG pathways"),
            ("reference_files/mapman_L1_TERM2GENE.tsv", "MapMan Level 1"),
            ("reference_files/rap_msu_map.tsv",         "RAP-MSU ID map"),
        ]:
            ok = _P(path).exists()
            st.markdown(f"{'✅' if ok else '❌'} {label}")

    st.divider()
    run_btn = st.button("🚀 Run Analysis", use_container_width=True)

    if run_btn:
        raw = gene_text.strip()
        if not raw and "_sample" in st.session_state: raw = st.session_state["_sample"]
        if uploaded: raw = uploaded.read().decode("utf-8")
        if not raw:
            st.error("Please paste gene IDs or upload a file.")
        else:
            genes_raw = list({g.strip() for g in re.split(r"[\n,;\t]+", raw) if g.strip()})
            with st.spinner("Mapping IDs…"):
                msu, rap, unmapped, stats = detect_and_map_ids(genes_raw)
                bg_genes = None
                if bg_file:
                    bg_raw   = bg_file.read().decode("utf-8")
                    bg_genes = [g.strip() for g in re.split(r"[\n,;\t]+", bg_raw) if g.strip()]
                st.session_state.update(
                    mapped_msu=msu, mapped_rap=rap, unmapped=unmapped,
                    background=bg_genes, go_results=None, kegg_results=None,
                    mapman_l1=None, mapman_l2_cache=None, mm_l2_selected=None)

            m1,m2,m3,m4 = st.columns(4)
            for col,val,lab,clr in [
                (m1,len(genes_raw),"Uploaded","#5c35d4"),
                (m2,len(msu),     "MSU mapped","#2e7d32"),
                (m3,len(rap),     "RAP mapped","#00838f"),
                (m4,len(unmapped),"Unmapped",  "#c62828"),
            ]:
                col.markdown(f"<div class='mc'><div class='v' style='color:{clr}'>{val}</div>"
                             f"<div class='l'>{lab}</div></div>", unsafe_allow_html=True)

            if len(set(msu+rap)) < 3:
                st.error("Too few genes mapped (< 3). Check ID format."); st.stop()
            if unmapped:
                st.markdown(f"<div class='warn'>⚠️ {len(unmapped)} gene(s) unmapped</div>",
                            unsafe_allow_html=True)
                st.download_button("⬇️ Unmapped genes", "\n".join(unmapped),
                                   "unmapped.txt","text/plain")

            prog = st.progress(0, "Running GO…")
            st.session_state.go_results = run_go_enrichment(
                msu, rap, bg_genes, p_cutoff, fdr_cutoff, min_genes)
            prog.progress(34, "Running KEGG…")
            st.session_state.kegg_results = run_kegg_enrichment(
                msu, rap, bg_genes, p_cutoff, fdr_cutoff, min_genes)
            prog.progress(67, "Running MapMan L1…")
            st.session_state.mapman_l1 = run_mapman_enrichment(
                msu, rap, bg_genes, p_cutoff, fdr_cutoff, 1, bin_level=1)
            prog.progress(100, "✅ Done!")

            s1,s2,s3 = st.columns(3)
            for col,k,lab in [(s1,"go_results","Sig. GO"),
                               (s2,"kegg_results","Sig. KEGG"),
                               (s3,"mapman_l1","Sig. MapMan")]:
                n = _sig(st.session_state[k], fdr_cutoff)
                col.markdown(f"<div class='mc'><div class='v'>{n}</div>"
                             f"<div class='l'>{lab}</div></div>", unsafe_allow_html=True)
            st.success("✅ Done! Navigate to the tabs.")

# ============================================================
# TAB 1 – GO
# ============================================================
with tabs[1]:
    st.markdown("### 🔵 GO Enrichment Analysis")
    _panel(st.session_state.go_results, "GO", "go",
           font_size, max_terms, fdr_cutoff)

# ============================================================
# TAB 2 – KEGG
# ============================================================
with tabs[2]:
    st.markdown("### 🟢 KEGG Pathway Enrichment")
    _panel(st.session_state.kegg_results, "KEGG", "kegg",
           font_size, max_terms, fdr_cutoff)

# ============================================================
# TAB 3 – MAPMAN
# ============================================================
with tabs[3]:
    st.markdown("### 🗺️ MapMan / GOMapMan Enrichment")
    st.markdown("<div class='inf'>Source: <b>GOMapMan NIB</b> — "
                "Oryza sativa MSU v7</div>", unsafe_allow_html=True)

    if not st.session_state.mapped_msu and not st.session_state.mapped_rap:
        st.info("Run analysis in the Input tab first.")
    else:
        df_l1 = st.session_state.get("mapman_l1")
        if df_l1 is None:
            with st.spinner("Running MapMan Level 1…"):
                df_l1 = run_mapman_enrichment(
                    st.session_state.mapped_msu, st.session_state.mapped_rap,
                    st.session_state.background, 1.0, 1.0, 1, bin_level=1)
                st.session_state.mapman_l1 = df_l1

        st.markdown("#### 📊 Level 1 – Top-level Bins")
        if df_l1 is None or df_l1.empty:
            st.markdown("<div class='warn'>⚠️ No MapMan terms found. "
                        "Check reference_files/mapman_L1_TERM2GENE.tsv exists "
                        "and genes are MSU (LOC_Os…) format.</div>",
                        unsafe_allow_html=True)
        else:
            sig_l1 = df_l1[df_l1["p_adjust"].astype(float) <= fdr_cutoff]
            st.markdown(f"**{len(sig_l1)} significant** / {len(df_l1)} total Level-1 bins")
            chart_l1 = st.radio("", ["Rich factor","Bar chart","Network","Table"],
                                 horizontal=True, key="mm_l1_chart")
            def_t  = "MapMan Level 1 – Functional Bin Enrichment"
            cust_t = st.text_input("✏️ Plot title:", value=def_t, key="mm_l1_title")
            top_l1 = (sig_l1 if not sig_l1.empty else df_l1).nsmallest(max_terms,"p_adjust")

            st.markdown("<div class='card'>", unsafe_allow_html=True)
            if chart_l1 == "Rich factor":
                kw  = {"df":top_l1,"title":cust_t,"font_size":font_size}
                img = plot_dotplot(**kw)
                show_fig(img); download_panel(img,"MapMan_L1_rf",plot_dotplot,kw)
            elif chart_l1 == "Bar chart":
                kw  = {"df":top_l1,"title":cust_t,"color":ONT_CLR["MapMan"],"font_size":font_size}
                img = plot_bar(**kw)
                show_fig(img); download_panel(img,"MapMan_L1_bar",plot_bar,kw)
            elif chart_l1 == "Network":
                all_g = st.session_state.mapped_msu + st.session_state.mapped_rap
                plot_network_cytoscape(top_l1, all_g, title=cust_t, max_terms=max_terms)
            else:
                disp=[c for c in ["GO_ID","GO_Term","Gene_Count","Total_Genes",
                      "Rich_Factor","pvalue","p_adjust","qvalue","geneID"] if c in df_l1.columns]
                st.dataframe(df_l1[disp], use_container_width=True, height=400)
            st.markdown("</div>", unsafe_allow_html=True)

        # Level 2 drill-down
        st.divider()
        st.markdown("#### 🔍 Level 2 – Sub-bin Drill-down")
        if df_l1 is not None and not df_l1.empty:
            def _lbl(bid):
                row = df_l1[df_l1["GO_ID"]==bid]
                if row.empty: return bid
                return f"{'✅' if float(row['p_adjust'].values[0])<=fdr_cutoff else '  '} Bin {bid} – {row['GO_Term'].values[0]} (FDR={float(row['p_adjust'].values[0]):.3f})"

            cs, cb2 = st.columns([3,1])
            with cs:
                sel_bin = st.selectbox("Select Level 1 bin:",
                    df_l1.sort_values("p_adjust")["GO_ID"].tolist(),
                    format_func=_lbl, key="mm_l1_sel")
            with cb2:
                st.markdown("<br>", unsafe_allow_html=True)
                run_l2 = st.button("🔎 Show Level 2", use_container_width=True)

            if run_l2:
                with st.spinner(f"Level 2 for bin {sel_bin}…"):
                    if st.session_state.mapman_l2_cache is None:
                        st.session_state.mapman_l2_cache = run_mapman_enrichment(
                            st.session_state.mapped_msu, st.session_state.mapped_rap,
                            st.session_state.background, 1.0, 1.0, 1, bin_level=2)
                    st.session_state.mm_l2_selected = sel_bin

            if st.session_state.get("mm_l2_selected") and st.session_state.get("mapman_l2_cache") is not None:
                sel   = st.session_state.mm_l2_selected
                mm2   = st.session_state.mapman_l2_cache
                sub2  = mm2[mm2["GO_ID"].str.startswith(sel+".") &
                             (mm2["GO_ID"].str.count(r"\.")==1)].copy()
                pname = df_l1[df_l1["GO_ID"]==sel]["GO_Term"].values
                pname = pname[0] if len(pname) else sel
                st.markdown(f"##### Level 2 under **Bin {sel} – {pname}**")
                if sub2.empty:
                    st.info(f"No Level 2 sub-bins for bin {sel}.")
                else:
                    sig2 = sub2[sub2["p_adjust"].astype(float) <= fdr_cutoff]
                    st.markdown(f"**{len(sig2)} significant** / {len(sub2)} sub-bins")
                    chart_l2 = st.radio("", ["Rich factor","Bar chart","Network","Table"],
                                        horizontal=True, key="mm_l2_chart")
                    def_t2  = f"MapMan Bin {sel} – Level 2"
                    cust_t2 = st.text_input("✏️ Plot title:", value=def_t2, key="mm_l2_title")
                    top2    = (sig2 if not sig2.empty else sub2).nsmallest(max_terms,"p_adjust")
                    st.markdown("<div class='card'>", unsafe_allow_html=True)
                    if chart_l2 == "Rich factor":
                        kw  = {"df":top2,"title":cust_t2,"font_size":font_size}
                        img = plot_dotplot(**kw)
                        show_fig(img); download_panel(img,f"MapMan_L2_{sel}_rf",plot_dotplot,kw)
                    elif chart_l2 == "Bar chart":
                        kw  = {"df":top2,"title":cust_t2,"color":"#9c27b0","font_size":font_size}
                        img = plot_bar(**kw)
                        show_fig(img); download_panel(img,f"MapMan_L2_{sel}_bar",plot_bar,kw)
                    elif chart_l2 == "Network":
                        all_g = st.session_state.mapped_msu+st.session_state.mapped_rap
                        plot_network_cytoscape(top2,all_g,title=cust_t2,max_terms=max_terms)
                    else:
                        disp=[c for c in ["GO_ID","GO_Term","Gene_Count","Total_Genes",
                              "Rich_Factor","pvalue","p_adjust","qvalue","geneID"] if c in sub2.columns]
                        st.dataframe(sub2[disp],use_container_width=True,height=300)
                    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# TAB 4 – FIGURE GALLERY
# ============================================================
with tabs[4]:
    st.markdown("### 🖼️ Figure Gallery")
    any_r = any(st.session_state[k] is not None
                for k in ["go_results","kegg_results","mapman_l1"])
    if not any_r:
        st.info("Run analysis first.")
    else:
        for key, lbl, clr in [("go_results","GO",BP_COLOR),
                               ("kegg_results","KEGG","#1a5276"),
                               ("mapman_l1","MapMan","#4a235a")]:
            df = st.session_state[key]
            if df is None or df.empty: continue
            top = df.nsmallest(max_terms, "p_adjust")
            st.markdown(f"#### {lbl}")
            gc1, gc2 = st.columns(2)
            with gc1:
                kw1 = {"df":top,"title":f"{lbl} – Bar Chart","color":clr,"font_size":font_size}
                img = plot_bar(**kw1)
                show_fig(img); download_panel(img,f"gallery_{lbl}_bar",plot_bar,kw1)
            with gc2:
                kw2 = {"df":top,"title":f"{lbl} – Rich Factor","font_size":font_size}
                img2 = plot_dotplot(**kw2)
                show_fig(img2); download_panel(img2,f"gallery_{lbl}_dot",plot_dotplot,kw2)
            st.divider()

# ============================================================
# TAB 5 – EXPORT
# ============================================================
with tabs[5]:
    st.markdown("### 💾 Export & Download")
    any_r = any(st.session_state[k] is not None
                for k in ["go_results","kegg_results","mapman_l1"])
    if not any_r:
        st.info("Run analysis first.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Enrichment tables**")
            for key, lbl in [("go_results","GO"),("kegg_results","KEGG"),("mapman_l1","MapMan")]:
                df = st.session_state[key]
                if df is not None and not df.empty:
                    st.download_button(f"⬇️ {lbl} CSV", df.to_csv(index=False),
                                       f"{lbl}_enrichment.csv","text/csv")
                    buf = BytesIO()
                    with pd.ExcelWriter(buf, engine="openpyxl") as w:
                        df.to_excel(w, index=False, sheet_name=lbl)
                    st.download_button(f"⬇️ {lbl} Excel", buf.getvalue(),
                                       f"{lbl}.xlsx",
                                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        with c2:
            st.markdown("**Session config**")
            cfg = {"mapped_msu":st.session_state.mapped_msu,
                   "mapped_rap":st.session_state.mapped_rap,
                   "settings":{"p_cutoff":p_cutoff,"fdr_cutoff":fdr_cutoff,
                                "min_genes":min_genes,"max_terms":max_terms}}
            st.download_button("⬇️ Session JSON", json.dumps(cfg,indent=2),
                               "session.json","application/json")
            all_g = list(set(st.session_state.mapped_msu+st.session_state.mapped_rap))
            if all_g:
                st.download_button("⬇️ Mapped genes", "\n".join(all_g),
                                   "mapped_genes.txt","text/plain")
