import re, io, gzip, pickle, requests
import pandas as pd
from pathlib import Path

OUT_DIR   = Path("reference_files")
CACHE_DIR = Path(".rice_cache")
OUT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

MSU_PAT = re.compile("LOC_Os[0-9]{2}g[0-9]+", re.IGNORECASE)
RAP_PAT = re.compile("Os[0-9]{2}g[0-9]+",     re.IGNORECASE)

def is_gene(s):
    s = str(s).strip()
    return bool(MSU_PAT.match(s) or RAP_PAT.match(s))

def strip_isoform(s):
    # LOC_Os01g01010.1 -> LOC_Os01g01010
    s = str(s).strip()
    dot = s.rfind(".")
    if dot > 0 and s[dot+1:].isdigit():
        return s[:dot]
    return s

def _save(df, path):
    df.to_csv(path, sep="\t", index=False)
    print("  saved: " + path.name + "  (" + str(len(df)) + " rows)")

def hdr(t):
    print("\n" + "="*60 + "\n" + t + "\n" + "="*60)

msu2rap = {}
rap2msu = {}

# ============================================================
# PART 1 - RAP <-> MSU
# ============================================================
hdr("PART 1: RAP MSU ID map")

def parse_rap_msu(text):
    m2r, r2m, rows = {}, {}, []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        skip = ("none", "na", "")
        raps = [x.strip() for x in parts[0].split(",")
                if x.strip().lower() not in skip]
        msus = [strip_isoform(x) for x in parts[1].split(",")
                if x.strip().lower() not in skip]
        msus = [m for m in msus if m]
        for r in raps:
            for m in msus:
                m2r.setdefault(m.upper(), []).append(r.upper())
                r2m.setdefault(r.upper(), []).append(m.upper())
                rows.append({"RAP": r.upper(), "MSU": m.upper()})
    return m2r, r2m, rows

candidates = [
    "RAP-MSU_2026-02-05.txt",
    "RAP-MSU_2026-02-05.txt.gz",
    "RAP-MSU.txt",
    "RAP-MSU.txt.gz",
    "RAP_MSU.txt",
]

loaded = False
for fname in candidates:
    p = Path(fname)
    if not p.exists():
        continue
    print("  Reading: " + fname + "  (" + str(round(p.stat().st_size/1e6,1)) + " MB)")
    try:
        if fname.endswith(".gz"):
            raw = gzip.decompress(p.read_bytes()).decode("utf-8", errors="ignore")
        else:
            raw = p.read_text(encoding="utf-8", errors="ignore")
        m2r, r2m, rows = parse_rap_msu(raw)
        if len(rows) == 0:
            print("  WARNING: 0 rows parsed from " + fname)
            for i, line in enumerate(raw.splitlines()[:3]):
                print("    line " + str(i) + ": " + repr(line[:100]))
            continue
        print("  rows: " + str(len(rows)) + "  MSU: " + str(len(m2r)) + "  RAP: " + str(len(r2m)))
        df_id = pd.DataFrame(rows).drop_duplicates()
        _save(df_id, OUT_DIR / "rap_msu_map.tsv")
        msu2rap = m2r
        rap2msu = r2m
        loaded = True
        break
    except Exception as ex:
        print("  ERROR: " + str(ex))

if not loaded:
    tsv = OUT_DIR / "rap_msu_map.tsv"
    if tsv.exists():
        print("  Loading existing rap_msu_map.tsv")
        df_id = pd.read_csv(tsv, sep="\t", dtype=str)
        for _, row in df_id.iterrows():
            m = strip_isoform(str(row.get("MSU",""))).upper()
            r = str(row.get("RAP","")).strip().upper()
            if m and r and m != "NAN" and r != "NAN":
                msu2rap.setdefault(m, []).append(r)
                rap2msu.setdefault(r, []).append(m)
        loaded = True
        print("  MSU: " + str(len(msu2rap)) + "  RAP: " + str(len(rap2msu)))

if loaded and msu2rap:
    with open(CACHE_DIR / "id_maps.pkl", "wb") as f:
        pickle.dump((msu2rap, rap2msu), f)
    print("  cached to .rice_cache/id_maps.pkl")
else:
    print("  WARNING: no ID map loaded")

# ============================================================
# PART 2 - GO
# ============================================================
hdr("PART 2: GO annotations")

def norm_ontology(val):
    mapping = {
        "biological_process": "BP",
        "molecular_function":  "MF",
        "cellular_component":  "CC",
        "biological process":  "BP",
        "molecular function":  "MF",
        "cellular component":  "CC",
        "p": "BP", "f": "MF", "c": "CC",
        "bp": "BP", "mf": "MF", "cc": "CC",
    }
    v = str(val).lower().strip()
    return mapping.get(v, v.upper()[:2] if len(v) >= 2 else "unknown")

def parse_tsv_go(text):
    df = pd.read_csv(io.StringIO(text), sep="\t", dtype=str,
                     on_bad_lines="skip", comment="!")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    print("    columns: " + str(df.columns.tolist()))
    col_map = {}
    for c in df.columns:
        if any(x in c for x in ["locus","gene_id","gene_stable","db_object","ensembl_gene"]):
            if "gene_id" not in col_map.values():
                col_map[c] = "gene_id"
        if re.search("go.?id|go.?accession|go_term_accession", c):
            col_map[c] = "GO_ID"
        if re.search("go.?term.?name|go.?name|name_1006|go_term$", c):
            if "GO_Term" not in col_map.values():
                col_map[c] = "GO_Term"
        if re.search("namespace|go.?domain|namespace_1003|aspect|ontology", c):
            if "ontology" not in col_map.values():
                col_map[c] = "ontology"
    df = df.rename(columns=col_map)
    if "GO_ID" not in df.columns:
        for c in df.columns:
            if df[c].dropna().head(30).str.match("GO:[0-9]+", na=False).any():
                df = df.rename(columns={c: "GO_ID"})
                break
    if "gene_id" not in df.columns:
        for c in df.columns:
            if df[c].dropna().head(30).apply(is_gene).sum() >= 3:
                df = df.rename(columns={c: "gene_id"})
                break
    if "gene_id" not in df.columns or "GO_ID" not in df.columns:
        return pd.DataFrame()
    df = df[df["gene_id"].apply(is_gene)].copy()
    df = df[df["GO_ID"].str.match("GO:[0-9]+", na=False)].copy()
    df["gene_id"] = df["gene_id"].str.upper().str.strip()
    if "GO_Term"  not in df.columns: df["GO_Term"]  = df["GO_ID"]
    if "ontology" not in df.columns: df["ontology"] = "unknown"
    df["ontology"] = df["ontology"].apply(norm_ontology)
    return df[["gene_id","GO_ID","GO_Term","ontology"]].drop_duplicates()

def parse_gaf(text):
    rows = []
    for line in text.splitlines():
        if line.startswith("!"):
            continue
        p = line.split("\t")
        if len(p) < 10:
            continue
        if "NOT" in p[3].upper():
            continue
        gene_id = p[1].strip()
        symbol  = p[2].strip()
        go_id   = p[4].strip()
        aspect  = p[8].strip().upper()
        go_name = p[9].strip()
        if not is_gene(gene_id):
            if is_gene(symbol):
                gene_id = symbol
            else:
                continue
        if not re.match("GO:[0-9]+", go_id):
            continue
        ont = {"P":"BP","F":"MF","C":"CC"}.get(aspect, "unknown")
        rows.append({"gene_id": gene_id.upper(), "GO_ID": go_id,
                     "GO_Term": go_name, "ontology": ont})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates()

def split_and_save_go(go_df):
    go_df["ontology"] = go_df["ontology"].apply(norm_ontology)
    out = go_df[["gene_id","GO_ID","GO_Term","ontology"]].drop_duplicates()
    _save(out, OUT_DIR / "go_TERM2GENE.tsv")
    for ont in ["BP","MF","CC"]:
        sub = out[out["ontology"] == ont]
        if not sub.empty:
            _save(sub, OUT_DIR / ("go_" + ont + "_TERM2GENE.tsv"))
        else:
            print("  WARNING: no " + ont + " terms found")
    summ = (out.groupby(["GO_ID","GO_Term","ontology"])["gene_id"]
            .nunique().reset_index()
            .rename(columns={"gene_id":"Gene_Count"})
            .sort_values("Gene_Count", ascending=False))
    _save(summ, OUT_DIR / "go_summary.tsv")
    print("  genes: " + str(out["gene_id"].nunique()))
    print("  terms: " + str(out["GO_ID"].nunique()))
    for ont in ["BP","MF","CC","unknown"]:
        s = out[out["ontology"] == ont]
        if not s.empty:
            print("  " + ont + ": " + str(s["GO_ID"].nunique()) + " terms, " + str(s["gene_id"].nunique()) + " genes")
    return out

go_df = pd.DataFrame()

existing = OUT_DIR / "go_TERM2GENE.tsv"
if existing.exists():
    print("  Found existing go_TERM2GENE.tsv")
    go_df = pd.read_csv(existing, sep="\t", dtype=str)
    go_df.columns = [c.strip() for c in go_df.columns]
    print("  columns: " + str(go_df.columns.tolist()))
    col_map = {}
    for c in go_df.columns:
        cl = c.lower()
        if any(x in cl for x in ["gene","locus","ensembl"]):
            if "gene_id" not in col_map.values():
                col_map[c] = "gene_id"
        if re.search("go.?id|accession", cl):
            col_map[c] = "GO_ID"
        if re.search("go.?term|go.?name|name_1006", cl):
            if "GO_Term" not in col_map.values():
                col_map[c] = "GO_Term"
        if re.search("ontology|namespace|domain|aspect", cl):
            if "ontology" not in col_map.values():
                col_map[c] = "ontology"
    go_df = go_df.rename(columns=col_map)
    if "gene_id" not in go_df.columns or "GO_ID" not in go_df.columns:
        print("  WARNING: missing gene_id or GO_ID, columns are: " + str(go_df.columns.tolist()))
        go_df = pd.DataFrame()
    else:
        if "GO_Term"  not in go_df.columns: go_df["GO_Term"]  = go_df["GO_ID"]
        if "ontology" not in go_df.columns: go_df["ontology"] = "unknown"
        go_df["gene_id"] = go_df["gene_id"].str.upper().str.strip()
        go_df = go_df[go_df["GO_ID"].str.match("GO:[0-9]+", na=False)]
        print("  rows: " + str(len(go_df)) + "  genes: " + str(go_df["gene_id"].nunique()))

if go_df.empty:
    local_go = [("go_annotation.tsv","tsv"), ("go_annotation.txt","tsv"),
                ("oryza_sativa.gaf","gaf"), ("oryza_sativa.gaf.gz","gaf")]
    for fname, fmt in local_go:
        p = Path(fname)
        if not p.exists():
            continue
        print("  Found: " + fname)
        try:
            if fname.endswith(".gz"):
                raw = gzip.decompress(p.read_bytes()).decode("utf-8", errors="ignore")
            else:
                raw = p.read_text(encoding="utf-8", errors="ignore")
            go_df = parse_gaf(raw) if fmt == "gaf" else parse_tsv_go(raw)
            if not go_df.empty:
                print("  rows: " + str(len(go_df)))
                break
        except Exception as ex:
            print("  ERROR: " + str(ex))

if go_df.empty:
    print("  Trying BioMart...")
    bm = ("https://plants.ensembl.org/biomart/martservice?query="
          "<?xml version='1.0' encoding='UTF-8'?>"
          "<!DOCTYPE Query><Query virtualSchemaName='plants_mart' "
          "formatter='TSV' header='1' uniqueRows='1' count=''>"
          "<Dataset name='osativa_eg_gene' interface='default'>"
          "<Attribute name='ensembl_gene_id'/>"
          "<Attribute name='go_id'/>"
          "<Attribute name='name_1006'/>"
          "<Attribute name='namespace_1003'/>"
          "</Dataset></Query>")
    try:
        r = requests.get(bm, timeout=180)
        r.raise_for_status()
        go_df = parse_tsv_go(r.text)
        if not go_df.empty:
            print("  BioMart rows: " + str(len(go_df)))
    except Exception as ex:
        print("  BioMart failed: " + str(ex))

if go_df.empty:
    print("  ERROR: no GO annotations found")
else:
    go_df = split_and_save_go(go_df)

# ============================================================
# PART 3 - KEGG
# ============================================================
hdr("PART 3: KEGG")

try:
    print("  Fetching pathway names...")
    r1 = requests.get("https://rest.kegg.jp/list/pathway/osa", timeout=30)
    r1.raise_for_status()
    pw_names = {}
    for line in r1.text.strip().splitlines():
        p = line.split("\t")
        if len(p) == 2:
            pw_names[p[0].strip()] = p[1].strip()
    print("  pathways: " + str(len(pw_names)))

    print("  Fetching gene-pathway links (60-120s)...")
    r2 = requests.get("https://rest.kegg.jp/link/osa/pathway", timeout=180)
    r2.raise_for_status()
    kegg2pw = {}
    for line in r2.text.strip().splitlines():
        p = line.split("\t")
        if len(p) == 2:
            kegg2pw.setdefault(p[1].strip(), []).append(p[0].strip())
    print("  KEGG gene entries: " + str(len(kegg2pw)))

    print("  Fetching gene list (extract LOC_Os IDs)...")
    r4 = requests.get("https://rest.kegg.jp/list/osa", timeout=120)
    r4.raise_for_status()
    kegg2msu = {}
    kegg2rap_local = {}
    for line in r4.text.strip().splitlines():
        p = line.split("\t")
        if len(p) < 2:
            continue
        kg   = p[0].strip()
        info = p[1].strip()
        mm = MSU_PAT.search(info)
        rr = RAP_PAT.search(info)
        if mm:
            kegg2msu[kg] = mm.group(0).upper()
        elif rr:
            kegg2rap_local[kg] = rr.group(0).upper()
    print("  MSU extracted: " + str(len(kegg2msu)) + "  RAP extracted: " + str(len(kegg2rap_local)))

    try:
        r3 = requests.get("https://rest.kegg.jp/conv/ncbi-geneid/osa", timeout=60)
        r3.raise_for_status()
        kegg2ncbi = {}
        for line in r3.text.strip().splitlines():
            p = line.split("\t")
            if len(p) == 2:
                kegg2ncbi[p[1].strip()] = p[0].strip().replace("ncbi-geneid:","")
        print("  KEGG->NCBI: " + str(len(kegg2ncbi)))
    except Exception as ex:
        print("  NCBI skipped: " + str(ex))
        kegg2ncbi = {}

    rows_kegg = []
    no_id = 0
    for kg, pws in kegg2pw.items():
        msu_id = kegg2msu.get(kg, "")
        rap_id = kegg2rap_local.get(kg, "")
        if msu_id and not rap_id:
            raps = msu2rap.get(msu_id, [])
            rap_id = raps[0] if raps else ""
        if rap_id and not msu_id:
            msus = rap2msu.get(rap_id, [])
            msu_id = msus[0] if msus else ""
        gene_id = msu_id or rap_id or kg
        if gene_id == kg:
            no_id += 1
        for pw in pws:
            rows_kegg.append({
                "pathway_id":   pw,
                "pathway_name": pw_names.get(pw, pw),
                "gene_id":      gene_id,
                "rap_id":       rap_id,
                "kegg_gene":    kg,
            })

    df_kegg = pd.DataFrame(rows_kegg).drop_duplicates()
    _save(df_kegg, OUT_DIR / "kegg_TERM2GENE.tsv")
    summ_k = (df_kegg.groupby(["pathway_id","pathway_name"])["gene_id"]
              .nunique().reset_index()
              .rename(columns={"gene_id":"Gene_Count"})
              .sort_values("Gene_Count", ascending=False))
    _save(summ_k, OUT_DIR / "kegg_summary.tsv")
    print("  pathways: " + str(df_kegg["pathway_id"].nunique()))
    print("  genes: " + str(df_kegg["gene_id"].nunique()))
    print("  fallback IDs: " + str(no_id))
    print(summ_k.head(10).to_string(index=False))

except Exception as ex:
    import traceback
    print("  KEGG failed: " + str(ex))
    traceback.print_exc()

# ============================================================
# PART 4 - MAPMAN
# ============================================================
hdr("PART 4: MapMan")

MAPMAN_FILE = None
for fname in ["osa_MSU_v7_2018-05-25_mapping.txt",
              "osa_MSU_v7_mapping.txt", "mapman_osa.txt"]:
    if Path(fname).exists():
        MAPMAN_FILE = Path(fname)
        break

if MAPMAN_FILE is None:
    print("  ERROR: MapMan file not found")
else:
    print("  File: " + str(MAPMAN_FILE))
    raw_lines = MAPMAN_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()
    sep = "\t" if "\t" in raw_lines[0] else ","
    header = raw_lines[0].strip().lstrip("\ufeff")
    cols = [c.strip().strip("'\"") for c in header.split(sep)]
    print("  columns: " + str(cols))

    col_u = [c.upper() for c in cols]
    def fi(cands):
        for cand in cands:
            for i, c in enumerate(col_u):
                if cand in c:
                    return i
        return None

    idx_bin  = fi(["BINCODE","BIN","L1"])
    idx_gene = fi(["IDENTIFIER","GENE_ID","GENE","MSU","LOC"])
    idx_name = fi(["NAME","FUNCTION","DESCRIPTION"])

    print("  BINCODE=" + str(idx_bin) + "  GENE=" + str(idx_gene) + "  NAME=" + str(idx_name))

    rows_mm = []
    sk_ng = 0
    sk_nb = 0
    for line in raw_lines[1:]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip().strip("'\"") for p in line.split(sep)]
        if len(parts) < 2:
            continue
        if idx_bin is not None and idx_gene is not None:
            bincode = parts[idx_bin]  if idx_bin  < len(parts) else ""
            gene_id = parts[idx_gene] if idx_gene < len(parts) else ""
            name    = parts[idx_name] if (idx_name is not None and idx_name < len(parts)) else ""
        else:
            bincode = gene_id = name = ""
            for pp in parts:
                if is_gene(pp) and not gene_id:
                    gene_id = pp
                elif re.match("[0-9]+(\\.[0-9]+)*$", pp) and not bincode:
                    bincode = pp
            for pp in parts:
                if pp not in (gene_id, bincode) and pp:
                    name = pp
                    break
        if not is_gene(gene_id):
            sk_ng += 1
            continue
        if not bincode:
            sk_nb += 1
            continue
        bc_parts = bincode.split(".")
        bc_clean = ".".join(str(int(x)) if x.isdigit() else x for x in bc_parts)
        lv = bc_clean.count(".") + 1
        rows_mm.append({
            "BINCODE":    bc_clean,
            "IDENTIFIER": gene_id.upper().strip(),
            "NAME":       name,
            "LEVEL":      lv,
        })

    df_mm = pd.DataFrame(rows_mm)
    print("  parsed: " + str(len(df_mm)) + " rows  (skipped " + str(sk_ng) + " no-gene, " + str(sk_nb) + " no-bin)")
    print("  genes: " + str(df_mm["IDENTIFIER"].nunique()))
    print(df_mm["LEVEL"].value_counts().sort_index().to_string())
    _save(df_mm, OUT_DIR / "mapman_parsed_full.tsv")

    def build_level_ref(df, level):
        def ancestor(bc, lv):
            p = str(bc).split(".")
            if len(p) < lv:
                return None
            return ".".join(p[:lv])
        df = df.copy()
        df["_term"] = df["BINCODE"].apply(lambda b: ancestor(b, level))
        df = df.dropna(subset=["_term"])
        if df.empty:
            return pd.DataFrame(columns=["TERM","NAME","GENE"])
        exact  = df[df["LEVEL"] == level]
        nm_ex  = exact.drop_duplicates("_term").set_index("_term")["NAME"].to_dict()
        nm_any = df.groupby("_term")["NAME"].agg(lambda x: x.mode().iloc[0]).to_dict()
        nm = {}
        nm.update(nm_any)
        nm.update(nm_ex)
        t2g = (df[["_term","IDENTIFIER"]].drop_duplicates()
               .rename(columns={"_term":"TERM","IDENTIFIER":"GENE"}))
        t2g["NAME"] = t2g["TERM"].map(nm)
        return t2g[["TERM","NAME","GENE"]].reset_index(drop=True)

    max_lv = int(df_mm["LEVEL"].max())
    for lv in range(1, max_lv + 1):
        ref = build_level_ref(df_mm, lv)
        _save(ref, OUT_DIR / ("mapman_L" + str(lv) + "_TERM2GENE.tsv"))

    ref_l1 = build_level_ref(df_mm, 1)
    summ_mm = (ref_l1.groupby(["TERM","NAME"])["GENE"]
               .nunique().reset_index()
               .rename(columns={"GENE":"Gene_Count","TERM":"BIN","NAME":"Name"})
               .sort_values("BIN", key=lambda x: pd.to_numeric(x, errors="coerce").fillna(999)))
    _save(summ_mm, OUT_DIR / "mapman_L1_bin_summary.tsv")
    ps = ref_l1[ref_l1["TERM"] == "1"]["GENE"].nunique()
    print("  PS bin 1: " + str(ps) + " genes (should be 303)")
    print(summ_mm.to_string(index=False))

# ============================================================
# DONE
# ============================================================
hdr("DONE")
for f in sorted(OUT_DIR.glob("*.tsv")):
    df_c = pd.read_csv(f, sep="\t", dtype=str)
    print("  " + f.name + ": " + str(len(df_c)) + " rows")
print("\nNext: rm -rf .rice_cache/ && streamlit run app.py")
