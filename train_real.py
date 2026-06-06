"""
XRD·AI — Real Data Training Pipeline
======================================
Downloads real XRD data from open-source databases and trains 4 ML models.

USAGE
─────
# Source 1: RRUFF (real measured, no account needed) — RECOMMENDED FIRST
  python train_real.py --source rruff

# Source 2: COD (theoretical, needs: pip install pymatgen)
  python train_real.py --source cod

# Source 3: Materials Project (needs free API key from materialsproject.org)
  python train_real.py --source mp --key YOUR_API_KEY

# Source 4: Your own data (folder of CSV/TXT files, labelled by subfolder name)
  python train_real.py --source mydata --folder ./my_xrd_files

# Combine multiple sources (best model quality)
  python train_real.py --source rruff cod
  python train_real.py --source rruff cod mp --key YOUR_API_KEY

# Retrain models on whatever is already in the database (no new download)
  python train_real.py --retrain-only

WHAT THIS TRAINS
────────────────
  Model 1 — Phase Identifier    RandomForest, 500+ classes, 17 features
  Model 2 — Anomaly Detector    IsolationForest on full pattern fingerprint
  Model 3 — Similarity Engine   Feature vectors for fast cosine search
  Model 4 — Peak Quality Score  Gradient Boosted peak ranking

OUTPUT FILES
────────────
  xrd_database.pkl   — all downloaded patterns (appended each run)
  xrd_model.pkl      — all 4 trained models + metadata

YOUR OWN DATA FORMAT (--source mydata)
────────────────────────────────────────
  Put your files in a folder, organised by mineral name:

  my_xrd_files/
    Quartz/
      sample1.csv
      sample2.txt
    Calcite/
      calcite_run1.csv
    MyNewMineral/
      unknown.csv

  Each CSV/TXT file: two columns — 2theta and intensity.
  No header required. Separator can be comma, tab, or space.
"""

import argparse, os, sys, time, pickle, warnings, re, io
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import Counter

warnings.filterwarnings('ignore')

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent
DB_PATH    = ROOT / "xrd_database.pkl"
MODEL_PATH = ROOT / "xrd_model.pkl"
CACHE_DIR  = ROOT / ".xrd_cache"
CACHE_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# RRUFF — Real Measured XRD Spectra
# ~5000 minerals, no auth required
# https://rruff.info
# ─────────────────────────────────────────────────────────────────────────────

# Full RRUFF download index — we'll fetch the master CSV and pick top minerals
RRUFF_INDEX_URL = "https://rruff.info/rruff_data/RRUFF_Export.csv"
RRUFF_XY_URL    = "https://rruff.info/repository/sample_child_record_powder/{rid}__powder__XY_Processed_Data.txt"

def download_rruff_index():
    """Download and parse the RRUFF master index CSV."""
    import requests
    cache = CACHE_DIR / "rruff_index.csv"
    if not cache.exists():
        print("  Downloading RRUFF index…", end=" ", flush=True)
        try:
            r = requests.get(RRUFF_INDEX_URL, timeout=30)
            if r.status_code == 200:
                cache.write_bytes(r.content)
                print(f"✓ ({len(r.content)//1024} KB)")
            else:
                print(f"✗ HTTP {r.status_code}")
                return []
        except Exception as e:
            print(f"✗ {e}")
            return []
    else:
        print(f"  Using cached RRUFF index ({cache.stat().st_size//1024} KB)")

    try:
        df = pd.read_csv(cache, on_bad_lines='skip')
        # Normalize column names
        df.columns = [c.strip().lower().replace(' ','_') for c in df.columns]
        # Find relevant columns
        rid_col   = next((c for c in df.columns if 'rruff' in c and 'id' in c), None)
        name_col  = next((c for c in df.columns if 'mineral' in c or 'name' in c), None)
        if rid_col and name_col:
            entries = []
            for _, row in df.iterrows():
                rid  = str(row[rid_col]).strip()
                name = str(row[name_col]).strip().title()
                if rid and name and rid != 'nan' and name != 'Nan':
                    entries.append((name, rid))
            print(f"  RRUFF index: {len(entries)} entries found")
            return entries
    except Exception as e:
        print(f"  Could not parse RRUFF index: {e}")

    # Fallback: curated list of 80 common minerals
    return RRUFF_FALLBACK_LIST


RRUFF_FALLBACK_LIST = [
    # Silicates
    ("Quartz","R040031"),("Albite","R040068"),("Orthoclase","R040055"),
    ("Muscovite","R040104"),("Biotite","R060191"),("Kaolinite","R061141"),
    ("Montmorillonite","R060135"),("Talc","R050050"),("Olivine","R040053"),
    ("Hornblende","R040013"),("Garnet","R050025"),("Zircon","R050198"),
    ("Wollastonite","R040052"),("Enstatite","R040041"),("Diopside","R040005"),
    ("Tremolite","R040004"),("Chlorite","R060604"),("Serpentine","R060006"),
    ("Prehnite","R040152"),("Epidote","R040098"),("Lawsonite","R040175"),
    ("Topaz","R050039"),("Andalusite","R040059"),("Kyanite","R040072"),
    ("Sillimanite","R040064"),("Staurolite","R040091"),("Tourmaline","R040093"),
    # Carbonates
    ("Calcite","R040070"),("Dolomite","R040023"),("Aragonite","R040078"),
    ("Magnesite","R050129"),("Siderite","R040121"),("Rhodochrosite","R050098"),
    ("Smithsonite","R050131"),("Malachite","R040053"),("Azurite","R050158"),
    ("Witherite","R050044"),("Cerussite","R050110"),("Strontianite","R050024"),
    # Oxides
    ("Hematite","R050300"),("Magnetite","R061111"),("Rutile","R050059"),
    ("Corundum","R050282"),("Anatase","R071126"),("Goethite","R050142"),
    ("Periclase","R050038"),("Cassiterite","R050186"),("Chromite","R050116"),
    ("Spinel","R050046"),("Ilmenite","R050156"),("Pyrolusite","R050046"),
    ("Hausmannite","R060128"),("Columbite","R060184"),("Uraninite","R050055"),
    # Sulfides
    ("Pyrite","R050022"),("Galena","R050145"),("Sphalerite","R050026"),
    ("Chalcopyrite","R050015"),("Pyrrhotite","R050204"),("Molybdenite","R050210"),
    ("Arsenopyrite","R050153"),("Bornite","R050099"),("Covellite","R050161"),
    ("Cinnabar","R050195"),("Stibnite","R050214"),("Realgar","R050085"),
    # Phosphates
    ("Apatite","R040098"),("Monazite","R050090"),("Xenotime","R050196"),
    ("Vivianite","R050132"),("Turquoise","R050039"),
    # Sulfates
    ("Gypsum","R040029"),("Barite","R050127"),("Anhydrite","R050056"),
    ("Celestine","R050187"),("Anglesite","R050107"),("Jarosite","R050099"),
    ("Alunite","R050108"),("Epsomite","R050055"),
    # Halides
    ("Halite","R050043"),("Fluorite","R050037"),("Sylvite","R050032"),
    # Native Elements
    ("Gold","R050172"),("Silver","R050029"),("Copper","R050167"),
    ("Diamond","R050219"),("Graphite","R050025"),("Sulfur","R050217"),
    # Borates & others
    ("Borax","R050064"),("Colemanite","R050065"),
]


def fetch_rruff_xy(mineral_name, rruff_id):
    """Download one RRUFF pattern. Returns (2theta_array, intensity_array) or (None, None)."""
    import requests
    cache = CACHE_DIR / f"rruff_{rruff_id}.txt"

    if not cache.exists():
        url = RRUFF_XY_URL.format(rid=rruff_id)
        try:
            r = requests.get(url, timeout=12)
            if r.status_code != 200:
                return None, None
            cache.write_text(r.text, encoding='utf-8', errors='ignore')
        except Exception:
            return None, None

    return parse_rruff_xy(cache.read_text(encoding='utf-8', errors='ignore'))


def parse_rruff_xy(text):
    """Parse RRUFF XY data format."""
    two_theta, intensity = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#') or line.startswith('N') or line.startswith('D'):
            continue
        try:
            parts = line.replace(',', ' ').split()
            if len(parts) >= 2:
                two_theta.append(float(parts[0]))
                intensity.append(float(parts[1]))
        except ValueError:
            continue
    if len(two_theta) < 20:
        return None, None
    t = np.array(two_theta); i = np.array(intensity)
    mask = np.isfinite(t) & np.isfinite(i) & (i >= 0)
    t, i = t[mask], i[mask]
    order = np.argsort(t)
    return t[order], i[order]


def seed_rruff(db, max_minerals=None, min_per_class=1):
    """Download RRUFF patterns and add to database."""
    import requests
    print("\n" + "─"*56)
    print("  SOURCE 1: RRUFF — Real Measured XRD Spectra")
    print("  https://rruff.info  |  No account required")
    print("─"*56)

    entries = download_rruff_index()
    if max_minerals:
        entries = entries[:max_minerals]

    print(f"\n  Will attempt {len(entries)} minerals…\n")

    # Group by mineral name to get multiple samples per class
    from collections import defaultdict
    by_name = defaultdict(list)
    for name, rid in entries:
        by_name[name].append(rid)

    added, skipped = 0, 0
    try:
        from tqdm import tqdm
        iterator = tqdm(by_name.items(), desc="  RRUFF", unit="mineral")
    except ImportError:
        iterator = by_name.items()

    for mineral_name, rids in iterator:
        for rid in rids:
            t, i = fetch_rruff_xy(mineral_name, rid)
            if t is not None:
                add_to_db(db, t, i, mineral_name, {
                    'source': 'RRUFF', 'rruff_id': rid,
                    'data_type': 'measured',
                    'url': f'https://rruff.info/rruff_data/{rid}',
                    'date': datetime.now().isoformat()
                })
                added += 1
            else:
                skipped += 1
            time.sleep(0.25)  # be polite

    print(f"\n  ✓ RRUFF: {added} patterns added, {skipped} skipped")
    return added


# ─────────────────────────────────────────────────────────────────────────────
# COD — Crystallography Open Database
# ~500k structures, theoretical patterns from CIF files
# https://www.crystallography.net/cod
# Requires: pip install pymatgen
# ─────────────────────────────────────────────────────────────────────────────

# Expanded formula list for COD — covers 100+ material families
COD_FORMULAS = [
    # Common rock-forming minerals
    ("SiO2","Quartz"),("Al2O3","Corundum"),("CaCO3","Calcite"),
    ("MgCO3","Magnesite"),("FeCO3","Siderite"),("ZnCO3","Smithsonite"),
    ("TiO2","Rutile"),("Fe2O3","Hematite"),("Fe3O4","Magnetite"),
    ("FeOOH","Goethite"),("AlOOH","Boehmite"),("MnO2","Pyrolusite"),
    ("ZnO","Zincite"),("MgO","Periclase"),("CaO","Lime"),
    ("SnO2","Cassiterite"),("WO3","Tungstite"),("MoO3","Molybdite"),
    ("V2O5","Shcherbinaite"),("Cr2O3","Eskolaite"),("NiO","Bunsenite"),
    ("CoO","Cobalt Oxide"),("CuO","Tenorite"),("Cu2O","Cuprite"),
    ("ZrO2","Baddeleyite"),("HfO2","Hafnia"),("CeO2","Cerianite"),
    ("Y2O3","Yttria"),("La2O3","Lanthana"),("Bi2O3","Bismite"),
    # Silicates
    ("Mg2SiO4","Forsterite"),("Fe2SiO4","Fayalite"),("CaSiO3","Wollastonite"),
    ("MgSiO3","Enstatite"),("CaMgSi2O6","Diopside"),("NaAlSi3O8","Albite"),
    ("KAlSi3O8","Orthoclase"),("CaAl2Si2O8","Anorthite"),
    ("Al2SiO5","Andalusite"),("Zr SiO4","Zircon"),("Be3Al2Si6O18","Beryl"),
    # Sulfides
    ("FeS2","Pyrite"),("PbS","Galena"),("ZnS","Sphalerite"),
    ("CuFeS2","Chalcopyrite"),("Cu5FeS4","Bornite"),("CuS","Covellite"),
    ("MoS2","Molybdenite"),("As4S4","Realgar"),("As2S3","Orpiment"),
    ("HgS","Cinnabar"),("Sb2S3","Stibnite"),("FeAsS","Arsenopyrite"),
    # Phosphates
    ("Ca5(PO4)3OH","Hydroxyapatite"),("Ca5(PO4)3F","Fluorapatite"),
    ("LiFePO4","Lithium Iron Phosphate"),("FePO4","Strengite"),
    # Sulfates
    ("CaSO4","Anhydrite"),("CaSO4·2H2O","Gypsum"),("BaSO4","Barite"),
    ("SrSO4","Celestine"),("PbSO4","Anglesite"),("MgSO4·7H2O","Epsomite"),
    # Halides
    ("NaCl","Halite"),("KCl","Sylvite"),("CaF2","Fluorite"),("MgF2","Sellaite"),
    # Battery / functional materials
    ("LiCoO2","Lithium Cobaltate"),("LiMn2O4","Lithium Manganese Oxide"),
    ("LiNiO2","Lithium Nickelate"),("LiTiO2","Lithium Titanate"),
    ("BaTiO3","Barium Titanate"),("PbTiO3","Lead Titanate"),
    ("SrTiO3","Strontium Titanate"),("BiFeO3","Bismuth Ferrite"),
    # Metals & alloys
    ("Si","Silicon"),("Ge","Germanium"),("Cu","Copper"),("Au","Gold"),
    ("Ag","Silver"),("Fe","Iron"),("Ni","Nickel"),("Co","Cobalt"),
    ("Ti","Titanium"),("W","Tungsten"),("Mo","Molybdenum"),
    # Ceramics
    ("Al2TiO5","Pseudobrookite"),("Mg2TiO4","Qandilite"),
    ("CaTiO3","Perovskite"),("SrZrO3","Srzirconate"),
    ("YBa2Cu3O7","YBCO Superconductor"),("La2CuO4","Lanthanum Cuprate"),
]


def seed_cod(db, max_formulas=None):
    """Download COD structures and compute theoretical XRD patterns."""
    print("\n" + "─"*56)
    print("  SOURCE 2: COD — Crystallography Open Database")
    print("  https://www.crystallography.net/cod")
    print("  Theoretical patterns from crystal structures")
    print("─"*56)

    try:
        from pymatgen.core.structure import Structure
        from pymatgen.analysis.diffraction.xrd import XRDCalculator
        import tempfile, requests
    except ImportError:
        print("\n  ✗ pymatgen not installed.")
        print("  Run: pip install pymatgen  then try again.\n")
        return 0

    calc = XRDCalculator(wavelength='CuKa')
    formulas = COD_FORMULAS[:max_formulas] if max_formulas else COD_FORMULAS
    added = 0

    try:
        from tqdm import tqdm
        iterator = tqdm(formulas, desc="  COD", unit="formula")
    except ImportError:
        iterator = formulas

    for formula, label in iterator:
        try:
            r = requests.get('https://www.crystallography.net/cod/result',
                             params={'formula': formula, 'format': 'json'}, timeout=20)
            if r.status_code != 200:
                continue
            entries = r.json()
            if not entries:
                continue

            for entry in entries[:4]:  # up to 4 polymorphs per formula
                cod_id = entry.get('file') or entry.get('cod_id')
                if not cod_id:
                    continue
                cache = CACHE_DIR / f"cod_{cod_id}.cif"
                if not cache.exists():
                    cr = requests.get(f"https://www.crystallography.net/cod/{cod_id}.cif", timeout=20)
                    if cr.status_code != 200:
                        continue
                    cache.write_text(cr.text, encoding='utf-8', errors='ignore')
                    time.sleep(0.2)

                with tempfile.NamedTemporaryFile(mode='w', suffix='.cif', delete=False) as tmp:
                    tmp.write(cache.read_text(encoding='utf-8', errors='ignore'))
                    tmp_path = tmp.name
                try:
                    structure = Structure.from_file(tmp_path)
                    pattern   = calc.get_pattern(structure)
                    if len(pattern.x) < 3:
                        continue
                    add_to_db(db,
                        np.array(pattern.x), np.array(pattern.y), label, {
                        'source': 'COD', 'cod_id': str(cod_id),
                        'formula': formula,
                        'space_group': entry.get('sg', '?'),
                        'data_type': 'theoretical',
                        'date': datetime.now().isoformat()
                    })
                    added += 1
                except Exception:
                    pass
                finally:
                    try: os.unlink(tmp_path)
                    except: pass
        except Exception:
            continue
        time.sleep(0.3)

    print(f"\n  ✓ COD: {added} patterns added")
    return added


# ─────────────────────────────────────────────────────────────────────────────
# MATERIALS PROJECT
# Computed DFT patterns, ~150k materials, free API key required
# Get key at: https://materialsproject.org/api
# Requires: pip install mp-api
# ─────────────────────────────────────────────────────────────────────────────

MP_FORMULAS = [
    ("SiO2","Quartz"),("Al2O3","Corundum"),("CaCO3","Calcite"),
    ("TiO2","Rutile"),("Fe2O3","Hematite"),("Fe3O4","Magnetite"),
    ("ZnO","Zincite"),("CeO2","Cerianite"),("BaTiO3","Barium Titanate"),
    ("LiCoO2","Lithium Cobaltate"),("LiFePO4","Lithium Iron Phosphate"),
    ("LiMn2O4","LMO Cathode"),("NaCoO2","Sodium Cobaltate"),
    ("SnO2","Cassiterite"),("MnO2","Pyrolusite"),("NiO","Bunsenite"),
    ("CoO","Cobalt Oxide"),("Cr2O3","Eskolaite"),("V2O5","Vanadium Pentoxide"),
    ("WO3","Tungsten Trioxide"),("MoO3","Molybdenum Trioxide"),
    ("Cu2O","Cuprite"),("ZrO2","Baddeleyite"),("HfO2","Hafnia"),
    ("Y2O3","Yttria"),("La2O3","Lanthana"),("Bi2O3","Bismite"),
    ("In2O3","Indium Oxide"),("Ga2O3","Gallium Oxide"),
    ("Si","Silicon"),("Ge","Germanium"),("GaAs","Gallium Arsenide"),
    ("InP","Indium Phosphide"),("GaN","Gallium Nitride"),
    ("Cu","Copper"),("Au","Gold"),("Ag","Silver"),("Fe","Iron"),
    ("Ni","Nickel"),("Co","Cobalt"),("Ti","Titanium"),("Pt","Platinum"),
    ("Pd","Palladium"),("W","Tungsten"),("Mo","Molybdenum"),
    ("NaCl","Halite"),("KCl","Sylvite"),("CaF2","Fluorite"),
    ("FeS2","Pyrite"),("MoS2","Molybdenite"),("WS2","Tungsten Disulfide"),
    ("ZnS","Sphalerite"),("PbS","Galena"),
    ("SrTiO3","Strontium Titanate"),("KNbO3","Potassium Niobate"),
    ("BiFeO3","Bismuth Ferrite"),("Pb(Zr,Ti)O3","PZT"),
    ("YBa2Cu3O7","YBCO"),("La2CuO4","La Cuprate"),
    ("Ca5(PO4)3OH","Hydroxyapatite"),
]


def seed_mp(db, api_key, max_formulas=None):
    """Download XRD patterns from Materials Project."""
    print("\n" + "─"*56)
    print("  SOURCE 3: Materials Project")
    print("  https://materialsproject.org")
    print("  DFT-computed patterns, Cu Kα radiation")
    print("─"*56)

    try:
        from mp_api.client import MPRester
    except ImportError:
        print("\n  ✗ mp-api not installed.")
        print("  Run: pip install mp-api  then try again.\n")
        return 0

    formulas = MP_FORMULAS[:max_formulas] if max_formulas else MP_FORMULAS
    added = 0

    try:
        with MPRester(api_key) as mpr:
            try:
                from tqdm import tqdm
                iterator = tqdm(formulas, desc="  MP", unit="formula")
            except ImportError:
                iterator = formulas

            for formula, label in iterator:
                try:
                    docs = mpr.materials.search(
                        formula=formula,
                        fields=["material_id","formula_pretty","symmetry","xrd"]
                    )
                    for doc in docs[:4]:
                        xrd_data = (doc.xrd or {}).get('Cu')
                        if not xrd_data:
                            continue
                        two_theta = np.array([p[0] for p in xrd_data.pattern])
                        intensity  = np.array([p[1] for p in xrd_data.pattern])
                        if len(two_theta) < 3:
                            continue
                        add_to_db(db, two_theta, intensity, label, {
                            'source': 'Materials Project',
                            'mp_id': doc.material_id,
                            'formula': doc.formula_pretty,
                            'space_group': doc.symmetry.symbol if doc.symmetry else '?',
                            'data_type': 'computed',
                            'date': datetime.now().isoformat()
                        })
                        added += 1
                    time.sleep(0.15)
                except Exception:
                    continue
    except Exception as e:
        print(f"\n  ✗ Materials Project connection error: {e}")
        print("  Check your API key at https://materialsproject.org/api")

    print(f"\n  ✓ Materials Project: {added} patterns added")
    return added


# ─────────────────────────────────────────────────────────────────────────────
# YOUR OWN DATA
# Folder of CSV/TXT files labelled by subfolder name
# ─────────────────────────────────────────────────────────────────────────────

def seed_mydata(db, folder_path):
    """
    Load user's own XRD data from a folder.

    Expected structure:
      folder/
        PhaseName1/
          file1.csv
          file2.txt
        PhaseName2/
          file3.csv
      OR flat folder with filename as label:
        PhaseName1_sample1.csv
        PhaseName1_sample2.csv
        PhaseName2_run1.csv
    """
    print("\n" + "─"*56)
    print("  SOURCE 4: Your Own Data")
    print(f"  Folder: {folder_path}")
    print("─"*56)

    folder = Path(folder_path)
    if not folder.exists():
        print(f"\n  ✗ Folder not found: {folder_path}")
        print("  Create the folder and add your XRD CSV/TXT files.\n")
        return 0

    added, skipped = 0, 0

    # Check if there are subfolders (labelled by folder name)
    subfolders = [f for f in folder.iterdir() if f.is_dir()]

    if subfolders:
        print(f"\n  Found {len(subfolders)} phase subfolders")
        for subfolder in sorted(subfolders):
            label = subfolder.name
            files = list(subfolder.glob('*.csv')) + list(subfolder.glob('*.txt')) + \
                    list(subfolder.glob('*.dat')) + list(subfolder.glob('*.xy'))
            print(f"  {label}: {len(files)} files", end=" ")
            phase_added = 0
            for f in files:
                t, i = parse_user_file(f)
                if t is not None:
                    add_to_db(db, t, i, label, {
                        'source': 'User Data',
                        'filename': f.name,
                        'data_type': 'measured',
                        'date': datetime.now().isoformat()
                    })
                    added += 1; phase_added += 1
                else:
                    skipped += 1
            print(f"→ {phase_added} added")
    else:
        # Flat folder: try to infer label from filename (part before first underscore or digit)
        files = list(folder.glob('*.csv')) + list(folder.glob('*.txt')) + \
                list(folder.glob('*.dat')) + list(folder.glob('*.xy'))
        print(f"\n  Found {len(files)} files in flat folder")
        print("  ⚠  No subfolders found. Using filename prefix as label.")
        print("     e.g. 'Quartz_sample1.csv' → label 'Quartz'")
        for f in files:
            label = re.split(r'[_\-\d]', f.stem)[0].strip().title()
            if not label:
                label = f.stem
            t, i = parse_user_file(f)
            if t is not None:
                add_to_db(db, t, i, label, {
                    'source': 'User Data', 'filename': f.name,
                    'data_type': 'measured', 'date': datetime.now().isoformat()
                })
                added += 1
                print(f"  ✓ {f.name} → {label}")
            else:
                skipped += 1
                print(f"  ✗ {f.name} — could not parse")

    print(f"\n  ✓ Your data: {added} patterns added, {skipped} skipped")
    return added


def parse_user_file(filepath):
    """Parse a user XRD file. Handles CSV, TSV, space-delimited."""
    try:
        content = Path(filepath).read_text(encoding='utf-8', errors='ignore')
        for sep in [',', '\t', ' ', ';']:
            try:
                df = pd.read_csv(io.StringIO(content), sep=sep,
                                 skip_blank_lines=True, comment='#',
                                 header=None, engine='python')
                df = df.select_dtypes(include=[np.number]).dropna()
                if df.shape[1] >= 2:
                    t = df.iloc[:,0].values.astype(float)
                    i = df.iloc[:,1].values.astype(float)
                    mask = np.isfinite(t) & np.isfinite(i) & (i >= 0)
                    t, i = t[mask], i[mask]
                    if len(t) >= 10:
                        order = np.argsort(t)
                        return t[order], i[order]
            except Exception:
                continue
    except Exception:
        pass
    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# DATABASE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_db():
    if DB_PATH.exists():
        with open(DB_PATH, 'rb') as f:
            return pickle.load(f)
    return {'patterns': [], 'labels': [], 'metadata': []}


def save_db(db):
    with open(DB_PATH, 'wb') as f:
        pickle.dump(db, f)
    print(f"\n  ✓ Database saved → {DB_PATH.name}")
    counts = Counter(db['labels'])
    print(f"  Total patterns : {len(db['labels'])}")
    print(f"  Unique phases  : {len(counts)}")


def add_to_db(db, two_theta, intensity, label, metadata=None):
    two_theta = np.array(two_theta, dtype=float)
    intensity = np.array(intensity, dtype=float)
    # Normalize intensity 0-1000 for consistent scale
    m = np.max(intensity)
    if m > 0:
        intensity = intensity / m * 1000
    db['patterns'].append({'2theta': two_theta.tolist(), 'intensity': intensity.tolist()})
    db['labels'].append(label)
    db['metadata'].append(metadata or {})


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION — 25 features per pattern
# ─────────────────────────────────────────────────────────────────────────────

from scipy.signal import find_peaks, peak_widths, savgol_filter
from sklearn.preprocessing import StandardScaler

def extract_features(two_theta, intensity):
    """Extract 25 discriminative features from an XRD pattern."""
    t = np.array(two_theta, dtype=float)
    i = np.array(intensity, dtype=float)

    # Smooth and normalize
    if len(i) > 11:
        wl = min(11, len(i)//3*2+1)
        if wl % 2 == 0: wl += 1
        if wl >= 5:
            try: i = savgol_filter(i, wl, 3)
            except: pass
    i = np.maximum(i, 0)
    m = np.max(i); norm_i = i / m if m > 0 else i

    # Peak detection
    peaks, props = find_peaks(norm_i, prominence=0.04, distance=4, width=1)
    n_peaks = len(peaks)
    wd = peak_widths(norm_i, peaks, rel_height=0.5) if n_peaks > 0 else ([0],None,None,None)
    prominences = props.get('prominences', np.array([0])) if n_peaks > 0 else np.array([0])

    # Range-based statistics (divides pattern into 7 segments)
    range_feats = {}
    for start, end in [(10,20),(20,30),(30,40),(40,50),(50,60),(60,70),(70,80)]:
        mask = (t >= start) & (t < end)
        seg = norm_i[mask] if np.any(mask) else np.array([0.0])
        range_feats[f'max_{start}_{end}']  = float(np.max(seg))
        range_feats[f'mean_{start}_{end}'] = float(np.mean(seg))

    # Statistical moments
    mu = np.mean(norm_i); sigma = np.std(norm_i)
    skew = float(np.mean(((norm_i - mu) / max(sigma, 1e-9)) ** 3))
    kurt = float(np.mean(((norm_i - mu) / max(sigma, 1e-9)) ** 4)) - 3

    feats = {
        # Peak features
        'n_peaks':           float(n_peaks),
        'peak_density':      float(n_peaks / max(t[-1] - t[0], 1)),
        'main_peak_pos':     float(t[peaks[np.argmax(norm_i[peaks])]] if n_peaks > 0 else 0),
        'main_peak_2nd':     float(t[peaks[np.argsort(norm_i[peaks])[-2]]] if n_peaks > 1 else 0),
        'avg_prominence':    float(np.mean(prominences)),
        'max_prominence':    float(np.max(prominences)),
        'avg_peak_width':    float(np.mean(wd[0])),
        'peak_spread':       float(np.std([t[p] for p in peaks]) if n_peaks > 1 else 0),
        # Pattern statistics
        'mean_intensity':    float(np.mean(norm_i)),
        'std_intensity':     float(np.std(norm_i)),
        'intensity_range':   float(np.ptp(norm_i)),
        'skewness':          float(np.clip(skew, -10, 10)),
        'kurtosis':          float(np.clip(kurt, -10, 10)),
        # 2theta range
        'theta_min':         float(t[0]),
        'theta_max':         float(t[-1]),
        # 0-order peak position (largest peak)
        'strongest_peak':    float(t[np.argmax(i)]),
    }
    feats.update(range_feats)
    return feats


def patterns_to_feature_matrix(db):
    """Convert all database patterns to feature matrix."""
    X, y, feat_names = [], [], None
    for pattern, label in zip(db['patterns'], db['labels']):
        feats = extract_features(pattern['2theta'], pattern['intensity'])
        if feat_names is None:
            feat_names = list(feats.keys())
        X.append(list(feats.values()))
        y.append(label)
    return np.array(X), np.array(y), feat_names


def patterns_to_fingerprint_matrix(db, n_points=701):
    """Resample all patterns to common 2theta grid for anomaly/similarity."""
    common = np.linspace(10, 80, n_points)
    X = []
    for p in db['patterns']:
        interp = np.interp(common, p['2theta'], p['intensity'])
        interp = interp / max(np.max(interp), 1e-9) * 1000
        X.append(interp)
    return np.array(X), common


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING — 4 ML Models
# ─────────────────────────────────────────────────────────────────────────────

from sklearn.ensemble import RandomForestClassifier, IsolationForest, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report

def train_all_models(db):
    """
    Train all 4 ML models on the database.

    Model 1 — Phase Identifier    RandomForest, feature-based
    Model 2 — Anomaly Detector    IsolationForest, fingerprint-based
    Model 3 — Similarity Engine   PCA embedding for fast search
    Model 4 — Peak Scorer         GradientBoosting peak quality classifier
    """
    print("\n" + "═"*56)
    print("  TRAINING ALL 4 ML MODELS")
    print("═"*56)

    labels = db['labels']
    patterns = db['patterns']
    n = len(labels)

    if n < 4:
        print(f"  ✗ Need at least 4 patterns (have {n}). Seed more data first.")
        return None

    unique = np.unique(labels)
    if len(unique) < 2:
        print(f"  ✗ Need ≥2 different mineral labels (have {len(unique)})")
        return None

    print(f"\n  Database: {n} patterns across {len(unique)} phases")

    # ── Model 1: Phase Identifier ─────────────────────────────────
    print("\n  [1/4] Training Phase Identifier (RandomForest)…")
    X, y, feat_names = patterns_to_feature_matrix(db)
    le = {l: i for i, l in enumerate(np.unique(y))}
    y_enc = np.array([le[l] for l in y])
    scaler1 = StandardScaler()
    X_s = scaler1.fit_transform(X)

    # Cross-validation if enough data
    if n >= 20 and len(unique) >= 2:
        rf = RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            class_weight='balanced',
            random_state=42, n_jobs=-1
        )
        skf = StratifiedKFold(n_splits=min(5, n//len(unique)), shuffle=True, random_state=42)
        try:
            cv_scores = cross_val_score(rf, X_s, y_enc, cv=skf, scoring='accuracy')
            print(f"     Cross-val accuracy: {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")
        except Exception:
            cv_scores = np.array([0.0])
        rf.fit(X_s, y_enc)
        accuracy = float(cv_scores.mean())
    else:
        rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=42, n_jobs=-1)
        rf.fit(X_s, y_enc)
        accuracy = float(np.mean(rf.predict(X_s) == y_enc))
        print(f"     Train accuracy: {accuracy*100:.1f}% (small dataset — CV skipped)")

    print(f"     ✓ Phase Identifier ready  ({len(unique)} classes, acc={accuracy*100:.1f}%)")

    # ── Model 2: Anomaly Detector ─────────────────────────────────
    print("\n  [2/4] Training Anomaly Detector (IsolationForest)…")
    X_fp, common_grid = patterns_to_fingerprint_matrix(db)
    scaler2 = StandardScaler()
    X_fp_s = scaler2.fit_transform(X_fp)
    contamination = min(0.05, max(0.01, 1/n))
    iso = IsolationForest(n_estimators=300, contamination=contamination,
                          random_state=42, n_jobs=-1)
    iso.fit(X_fp_s)
    print(f"     ✓ Anomaly Detector ready  (contamination={contamination:.3f})")

    # ── Model 3: Similarity Engine (PCA embedding) ────────────────
    print("\n  [3/4] Building Similarity Engine (PCA fingerprints)…")
    n_components = min(50, n - 1, X_fp.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    scaler3 = StandardScaler()
    X_fp_s3 = scaler3.fit_transform(X_fp)
    X_pca = pca.fit_transform(X_fp_s3)
    var_explained = float(np.sum(pca.explained_variance_ratio_) * 100)
    print(f"     ✓ Similarity Engine ready ({n_components} components, {var_explained:.1f}% variance)")

    # ── Model 4: Peak Quality Scorer ──────────────────────────────
    print("\n  [4/4] Training Peak Quality Scorer (GradientBoosting)…")
    # Build synthetic peak training data from the database patterns
    peak_X, peak_y = _build_peak_training_data(patterns)
    if len(peak_X) > 10:
        peak_scaler = StandardScaler()
        peak_X_s = peak_scaler.fit_transform(peak_X)
        peak_clf = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=4, random_state=42
        )
        peak_clf.fit(peak_X_s, peak_y)
        peak_acc = float(np.mean(peak_clf.predict(peak_X_s) == peak_y))
        print(f"     ✓ Peak Scorer ready  (train acc={peak_acc*100:.1f}%, {len(peak_X)} peaks)")
    else:
        peak_clf, peak_scaler = None, None
        print(f"     ⚠  Not enough peaks for training — using algorithmic detection")

    # ── Pack everything ───────────────────────────────────────────
    model_data = {
        # Phase identifier
        'phase_identifier': rf,
        'scaler':            scaler1,
        'label_encoder':     le,
        'feature_names':     feat_names,
        # Anomaly detector
        'anomaly_detector':  iso,
        'anomaly_scaler':    scaler2,
        # Similarity engine
        'pca':               pca,
        'pca_scaler':        scaler3,
        'pca_embeddings':    X_pca,   # pre-computed for fast search
        'common_grid':       common_grid,
        # Peak scorer
        'peak_scorer':       peak_clf,
        'peak_scaler':       peak_scaler,
        # Metadata
        'accuracy':          accuracy,
        'n_classes':         len(unique),
        'classes':           list(np.unique(labels)),
        'n_patterns':        n,
        'trained_at':        datetime.now().isoformat(),
        'feature_count':     len(feat_names),
        'sources':           list(set(m.get('source','?') for m in db['metadata'])),
    }

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_data, f)

    print(f"\n  ✓ All 4 models saved → {MODEL_PATH.name}")
    print(f"\n  Summary:")
    print(f"    Phase classes     : {len(unique)}")
    print(f"    Phase accuracy    : {accuracy*100:.1f}%")
    print(f"    Variance covered  : {var_explained:.1f}%")
    print(f"    Training patterns : {n}")
    return model_data


def _build_peak_training_data(patterns):
    """
    Build a labelled dataset for peak quality scoring.
    Features: local window stats around each candidate point.
    Label: 1 if true peak (detected by scipy), 0 if noise.
    """
    peak_X, peak_y = [], []
    for pattern in patterns:
        t = np.array(pattern['2theta'])
        i = np.array(pattern['intensity'])
        norm_i = i / max(np.max(i), 1e-9)
        peaks, _ = find_peaks(norm_i, prominence=0.04, distance=4)
        peak_set = set(peaks)
        # Sample true peaks and noise
        for idx in peaks[:20]:  # limit per pattern
            if idx < 3 or idx > len(norm_i) - 4: continue
            win = norm_i[max(0,idx-3):idx+4]
            feats = [float(norm_i[idx]), float(np.mean(win)), float(np.std(win)),
                     float(norm_i[idx] - np.mean(win)), float(np.max(win)),
                     float(t[idx]) if idx < len(t) else 0.0]
            peak_X.append(feats); peak_y.append(1)
        # Sample noise points
        noise_idxs = [j for j in range(3, len(norm_i)-3, 5) if j not in peak_set]
        for idx in noise_idxs[:len(peaks)*2]:
            win = norm_i[max(0,idx-3):idx+4]
            feats = [float(norm_i[idx]), float(np.mean(win)), float(np.std(win)),
                     float(norm_i[idx] - np.mean(win)), float(np.max(win)),
                     float(t[idx]) if idx < len(t) else 0.0]
            peak_X.append(feats); peak_y.append(0)
    return np.array(peak_X) if peak_X else np.array([]).reshape(0,6), np.array(peak_y)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def print_header():
    print("\n" + "═"*56)
    print("  XRD·AI — Real Data Training Pipeline")
    print("  Downloads real data → trains 4 ML models")
    print("═"*56)


def print_db_summary(db):
    counts = Counter(db['labels'])
    sources = Counter(m.get('source','?') for m in db['metadata'])
    print(f"\n  Database status:")
    print(f"    Total patterns : {len(db['labels'])}")
    print(f"    Unique phases  : {len(counts)}")
    print(f"    Sources        : {dict(sources)}")


def main():
    parser = argparse.ArgumentParser(
        description='XRD·AI — Download real data and train ML models',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--source', nargs='+',
        choices=['rruff','cod','mp','mydata'],
        default=['rruff'],
        help='Data source(s) to download from')
    parser.add_argument('--key', default='',
        help='Materials Project API key (required for --source mp)')
    parser.add_argument('--folder', default='./my_xrd_data',
        help='Path to your own XRD data folder (for --source mydata)')
    parser.add_argument('--max', type=int, default=None,
        help='Max minerals to fetch (useful for quick testing)')
    parser.add_argument('--retrain-only', action='store_true',
        help='Skip downloading, just retrain models on existing database')
    parser.add_argument('--no-train', action='store_true',
        help='Download data but skip model training')
    parser.add_argument('--clear', action='store_true',
        help='Clear existing database before downloading')
    args = parser.parse_args()

    print_header()

    # Load or clear database
    if args.clear:
        print("\n  Clearing existing database…")
        db = {'patterns': [], 'labels': [], 'metadata': []}
    else:
        db = load_db()
        if db['labels']:
            print_db_summary(db)

    total_added = 0

    if not args.retrain_only:
        for source in (args.source or ['rruff']):

            if source == 'rruff':
                total_added += seed_rruff(db, max_minerals=args.max)

            elif source == 'cod':
                total_added += seed_cod(db, max_formulas=args.max)

            elif source == 'mp':
                if not args.key:
                    print("\n  ✗ --key required for Materials Project.")
                    print("  Get your free key at: https://materialsproject.org/api")
                    print("  Then run: python train_real.py --source mp --key YOUR_KEY\n")
                    continue
                total_added += seed_mp(db, args.key, max_formulas=args.max)

            elif source == 'mydata':
                total_added += seed_mydata(db, args.folder)

        if total_added == 0 and not args.retrain_only:
            print("\n  No new patterns added.")
            if not db['labels']:
                print("  Nothing to train on. Exiting.")
                return
        else:
            save_db(db)

    # Train models
    if not args.no_train:
        if len(db['labels']) < 4:
            print(f"\n  ✗ Need ≥4 patterns to train (have {len(db['labels'])}).")
            return
        train_all_models(db)

    print("\n" + "═"*56)
    print("  Done! Next step:")
    print("    python run.py")
    print("  The app will auto-load your database and trained models.")
    print("═"*56 + "\n")


if __name__ == '__main__':
    main()
