# ANVI — Automated Nanostructure Visualization Interface

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.0%2B-black?style=for-the-badge&logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**AI-powered X-Ray Diffraction (XRD) pattern analysis platform**  
*Trained on real crystallographic data from open-source databases*

</div>

---

## Overview

ANVI is a full-stack web application that brings machine learning to X-Ray Diffraction analysis. It identifies mineral phases, detects anomalies, scores peaks, and matches patterns — all using models trained on real laboratory-measured and computationally derived XRD data from globally recognized open-source databases.

Built for researchers, students, and materials scientists who need fast, intelligent XRD analysis without proprietary software.

---

## Features

- **Phase Identification** — RandomForest classifier trained on 500+ mineral classes, returns top predictions with confidence percentages
- **Anomaly Detection** — Isolation Forest flags patterns that deviate from known crystallographic signatures
- **ML-Enhanced Peak Detection** — Gradient Boosting scorer ranks peaks as real signal vs noise
- **Pattern Similarity Search** — PCA-embedding based cosine search through the full reference database
- **Live Database Queries** — Fetch patterns directly from COD and Materials Project inside the app
- **Real Data Training** — Models trained on actual RRUFF laboratory measurements, not synthetic data
- **Drag & Drop Upload** — Supports CSV, TXT, DAT, XY file formats
- **Export / Import** — Save and reload your database as JSON

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python, Flask |
| ML Models | scikit-learn (RandomForest, IsolationForest, GradientBoosting, PCA) |
| Signal Processing | SciPy (find_peaks, savgol_filter) |
| Data | pandas, numpy |
| Visualization | matplotlib |
| Crystal Structure | pymatgen (optional, for COD integration) |
| Frontend | Vanilla HTML / CSS / JavaScript (Apple-style UI) |

---

## Data Sources

| Source | Type | Size | Auth |
|--------|------|------|------|
| [RRUFF](https://rruff.info) | Real measured lab spectra | ~5,000 minerals | None required |
| [COD](https://www.crystallography.net/cod) | Theoretical (from CIF structures) | ~500,000 structures | None required |
| [Materials Project](https://materialsproject.org) | DFT-computed patterns | ~150,000 materials | Free API key |

---

## Project Structure

```
ANVI/
├── app.py                  # Flask backend — REST API
├── train_real.py           # Offline training pipeline
├── seed_database.py        # Database seeder
├── run.py                  # Cross-platform launcher
├── requirements.txt        # Python dependencies
├── MASTER_PROMPT.md        # Full project specification
└── templates/
    └── index.html          # Complete frontend (single file)
```

---

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ANVI.git
cd ANVI
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install tqdm requests
```

### 3. Download real data and train models

```bash
# Option 1 — RRUFF (recommended, no account needed, ~20 min)
python train_real.py --source rruff

# Option 2 — COD (needs pymatgen)
pip install pymatgen
python train_real.py --source cod

# Option 3 — Materials Project (needs free API key)
pip install mp-api
python train_real.py --source mp --key YOUR_API_KEY

# Option 4 — Your own XRD data
python train_real.py --source mydata --folder ./my_xrd_data

# Best — combine all sources
python train_real.py --source rruff cod mp --key YOUR_API_KEY
```

### 4. Launch the app

```bash
python run.py
```

Opens automatically at **http://localhost:5050**

---

## Usage

### Your Own Data Format

For `--source mydata`, organise your files by mineral name:

```
my_xrd_data/
├── Quartz/
│   ├── sample1.csv
│   └── sample2.txt
├── Calcite/
│   └── run1.csv
└── MyNewPhase/
    └── unknown.csv
```

Each file: two columns — **2theta** and **intensity**. No header required. Comma, tab, or space separated.

### App Workflow

```
Upload XRD file  →  Detect Peaks  →  Identify Phase  →  Check Anomaly  →  Match Pattern
```

---

## The 4 ML Models

| Model | Algorithm | Input | Output |
|-------|-----------|-------|--------|
| Phase Identifier | RandomForest (500 trees) | 25 signal features | Phase name + confidence % |
| Anomaly Detector | Isolation Forest | Full pattern fingerprint (701 pts) | Normal / Anomaly + score |
| Similarity Engine | PCA + Cosine similarity | Pattern fingerprint | Top N closest matches |
| Peak Scorer | Gradient Boosting | Local window features | Real peak vs noise score |

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/upload` | Upload XRD file |
| POST | `/api/generate-demo` | Generate synthetic pattern |
| POST | `/api/detect-peaks` | Run peak detection |
| POST | `/api/predict` | Identify phase |
| POST | `/api/find-matches` | Similarity search |
| POST | `/api/detect-anomaly` | Anomaly detection |
| POST | `/api/pca` | PCA visualization |
| POST | `/api/train` | Retrain models |
| POST | `/api/database/add` | Add pattern to DB |
| GET | `/api/database/stats` | Database statistics |
| GET | `/api/database/export` | Export DB as JSON |
| POST | `/api/query/cod` | Live COD query |
| POST | `/api/query/mp` | Live Materials Project query |
| GET | `/api/status` | App + model status |

---

## Deployment

### Local
```bash
python run.py
```

### Cloud (Render + Netlify)

**Backend on Render:**
- Connect GitHub repo
- Start command: `gunicorn app:app --bind 0.0.0.0:$PORT`

**Frontend on Netlify:**
- In `index.html`, set: `const BACKEND_URL = 'https://your-app.onrender.com'`
- Drag and drop `index.html` + `netlify.toml`

---

## Screenshots

Peak detection 

<img width="1919" height="910" alt="Screenshot 2026-03-16 105016" src="https://github.com/user-attachments/assets/7bd68e62-2b83-4d0b-bf9c-a4036dfbe866" />  


<img width="1915" height="911" alt="Screenshot 2026-03-16 104842" src="https://github.com/user-attachments/assets/68a004a0-fcb4-4022-8173-bc1c39f42e01" />


<img width="1919" height="907" alt="Screenshot 2026-03-16 104746" src="https://github.com/user-attachments/assets/6b95a248-ba73-4268-843d-f3dc50e1eab9" /> 


Home Tab 

<img width="1919" height="912" alt="Screenshot 2026-04-09 171452" src="https://github.com/user-attachments/assets/b2c9a24f-5c0d-4e93-9f10-2bbb55eefc13" />  


---

## Acknowledgements

- [RRUFF Project](https://rruff.info) — University of Arizona, real mineral XRD spectra
- [Crystallography Open Database](https://www.crystallography.net/cod) — Open-access crystal structures
- [Materials Project](https://materialsproject.org) — Lawrence Berkeley National Laboratory
- [pymatgen](https://pymatgen.org) — Python Materials Genomics library
- [scikit-learn](https://scikit-learn.org) — Machine learning in Python

---

## License

MIT License — free to use, modify, and distribute.

---

<div align="center">
Built with Python · scikit-learn · Flask · Real crystallographic data
</div>
