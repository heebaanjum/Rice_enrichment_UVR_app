import re, io, gzip, pickle, requests
import pandas as pd
from pathlib import Path

CACHE_DIR = Path(".rice_cache")
REF_DIR   = Path("reference_files")
CACHE_DIR.mkdir(exist_ok=True)
REF_DIR.mkdir(exist_ok=True)

MSU_PAT = re.compile(r"LOC_Os\d{2}g\d+", re.I)
RAP_PAT = re.compile(r"Os\d{2}g\d+",     re.I)
TX_PAT  = re.compile(r"\.\d+$")

def is_msu(s): return bool(MSU_PAT.match(str(s).strip()))
def is_rap(s): return bool(RAP_PAT.match(str(s).strip()))
def is_gene(s): return is_msu(s) or is_rap(s)
def strip_tx(s): return TX_PAT.sub("", str(s).strip())

def _classify(g):
    if is_msu(g): return "MSU"
    if is_rap(g): return "RAP"
    return "UNKNOWN"

# ── ID map ───────────────────────────────────────────────────
def get_id_maps():
    cache = CACHE_DIR / "id_maps.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)

    tsv = REF_DIR / "rap_msu_map.tsv"
    if tsv.exists():
        df = pd.read_csv(tsv, sep="\t", dtype=str)
        m2r, r2m = {}, {}
        for _, row in df.iterrows():
            m = strip_tx(str(row.get("MSU",""))).upper()
            r = str(row.get("RAP","")).strip().upper()
            if m and r and m != "NAN" and r != "NAN":
                m2r.setdefault(m, []).append(r)
                r2m.setdefault(r, []).append(m)
        if m2r:
            with open(cache, "wb") as f: pickle.dump((m2r, r2m), f)
            print(f"[ID map] {len(m2r):,} MSU  {len(r2m):,} RAP")
            return m2r, r2m

    # Try raw file
    for fname in ["RAP-MSU_2026-02-05.txt", "RAP-MSU.txt"]:
        p = Path(fname)
        if not p.exists(): continue
        print(f"[ID map] Parsing {fname}")
        raw = p.read_text(encoding="utf-8", errors="ignore")
        m2r, r2m, rows = {}, {}, []
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith("#"): continue
            parts = line.split("\t")
            if len(parts) < 2: continue
            skip = ("none","na","")
            raps = [x.strip() for x in parts[0].split(",") if x.strip().lower() not in skip]
            msus = [strip_tx(x) for x in parts[1].split(",") if x.strip().lower() not in skip]
            msus = [m for m in msus if m]
            for r in raps:
                for m in msus:
                    m2r.setdefault(m.upper(), []).append(r.upper())
                    r2m.setdefault(r.upper(), []).append(m.upper())
                    rows.append({"RAP": r.upper(), "MSU": m.upper()})
        if rows:
            pd.DataFrame(rows).drop_duplicates().to_csv(REF_DIR/"rap_msu_map.tsv", sep="\t", index=False)
            with open(cache, "wb") as f: pickle.dump((m2r, r2m), f)
            print(f"[ID map] {len(m2r):,} MSU  {len(r2m):,} RAP  saved")
            return m2r, r2m

    print("[ID map] Not found")
    return {}, {}

def detect_and_map_ids(genes):
    m2r, r2m = get_id_maps()
    msu, rap, unmapped = [], [], []
    stats = {"msu":0,"rap":0,"unknown":0}
    for g in genes:
        g = g.strip(); k = _classify(g)
        stats[k.lower()] = stats.get(k.lower(), 0) + 1
        if k == "MSU":
            msu.append(g.upper())
            rap.extend(m2r.get(g.upper(), []))
        elif k == "RAP":
            rap.append(g.upper())
            ms = r2m.get(g.upper(), [])
            msu.extend(ms) if ms else msu.append(g.upper())
        else:
            unmapped.append(g)
    return list(dict.fromkeys(msu)), list(dict.fromkeys(rap)), unmapped, stats

# ── Loaders ──────────────────────────────────────────────────
def load_go_annotations():
    ref = REF_DIR / "go_TERM2GENE.tsv"
    if not ref.exists(): return pd.DataFrame()
    df = pd.read_csv(ref, sep="\t", dtype=str)
    df["gene_id"] = df["gene_id"].str.upper().str.strip()
    return df

def load_kegg_annotations():
    ref = REF_DIR / "kegg_TERM2GENE.tsv"
    if not ref.exists(): return pd.DataFrame()
    df = pd.read_csv(ref, sep="\t", dtype=str)
    df["gene_id"] = df["gene_id"].str.upper().str.strip()
    if "rap_id" in df.columns:
        df["rap_id"] = df["rap_id"].str.upper().str.strip()
    return df

def load_mapman_level(level):
    ref = REF_DIR / f"mapman_L{level}_TERM2GENE.tsv"
    if not ref.exists(): return pd.DataFrame()
    df = pd.read_csv(ref, sep="\t", dtype=str)
    df["GENE"] = df["GENE"].str.upper().str.strip()
    return df

def get_available_mapman_levels():
    levels = {}
    for f in sorted(REF_DIR.glob("mapman_L*_TERM2GENE.tsv")):
        m = re.search(r"mapman_L(\d+)_TERM2GENE", f.name)
        if m:
            lv = int(m.group(1))
            df = pd.read_csv(f, sep="\t", dtype=str, usecols=["TERM"])
            levels[lv] = df["TERM"].nunique()
    return levels
