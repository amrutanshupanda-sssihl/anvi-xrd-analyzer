"""
XRD·AI — Web Application Backend
==================================
Flask REST API with:
  - Auto-loads pre-seeded database (from seed_database.py)
  - Auto-loads pre-trained ML model
  - Live COD / Materials Project query endpoints
  - Full XRD analysis pipeline
"""

from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO, StringIO
import base64, json, pickle, os, warnings, threading
warnings.filterwarnings('ignore')
from datetime import datetime
from collections import Counter
from pathlib import Path

from scipy.signal import find_peaks, peak_widths, savgol_filter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Optional: pymatgen for CIF / COD
try:
    from pymatgen.core.structure import Structure
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    HAS_PYMATGEN = True
except ImportError:
    HAS_PYMATGEN = False

# Optional: Materials Project
try:
    from mp_api.client import MPRester
    HAS_MP = True
except ImportError:
    HAS_MP = False

app = Flask(__name__, static_folder='static', template_folder='templates')
app.secret_key = 'xrd-analyzer-secret-key-2024'

SCRIPT_DIR = Path(__file__).parent
DB_PATH    = SCRIPT_DIR / "xrd_database.pkl"
MODEL_PATH = SCRIPT_DIR / "xrd_model.pkl"

# ─── In-Memory State ──────────────────────────────────────────────
state = {
    'data': None,
    'database': {'patterns': [], 'labels': [], 'metadata': []},
    'ml_models': {
        'phase_identifier': None, 'scaler': None,
        'label_encoder': None, 'feature_names': None,
        'anomaly_detector': None, 'anomaly_scaler': None,
        'pca': None, 'pca_scaler': None, 'pca_embeddings': None,
        'peak_scorer': None, 'peak_scaler': None,
        'common_grid': None,
    },
    'model_meta': {},
    'last_cif_analysis': None
}

# ─── Startup: load persisted database and model ───────────────────
def load_persisted_data():
    """Load pre-seeded database and pre-trained model from disk on startup."""
    # Load database
    if DB_PATH.exists():
        try:
            with open(DB_PATH, "rb") as f:
                db = pickle.load(f)
            state['database'] = db
            n = len(db.get('labels', []))
            print(f"  ✓ Loaded database from disk: {n} patterns")
        except Exception as e:
            print(f"  ✗ Could not load database: {e}")
    else:
        print(f"  ℹ  No pre-seeded database found.")
        print(f"     Run: python seed_database.py   to populate with real data")

    # Load model
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                m = pickle.load(f)
            state['ml_models']['phase_identifier'] = m['phase_identifier']
            state['ml_models']['scaler']            = m['scaler']
            state['ml_models']['label_encoder']     = m['label_encoder']
            state['ml_models']['feature_names']     = m['feature_names']
            state['ml_models']['anomaly_detector']  = m.get('anomaly_detector')
            state['ml_models']['anomaly_scaler']    = m.get('anomaly_scaler')
            state['ml_models']['pca']               = m.get('pca')
            state['ml_models']['pca_scaler']        = m.get('pca_scaler')
            state['ml_models']['pca_embeddings']    = m.get('pca_embeddings')
            state['ml_models']['peak_scorer']       = m.get('peak_scorer')
            state['ml_models']['peak_scaler']       = m.get('peak_scaler')
            state['ml_models']['common_grid']       = m.get('common_grid')
            state['model_meta'] = {
                'accuracy':    m.get('accuracy', 0),
                'n_classes':   m.get('n_classes', 0),
                'classes':     m.get('classes', []),
                'trained_at':  m.get('trained_at', ''),
                'n_patterns':  m.get('n_patterns', 0),
            }
            print(f"  ✓ Loaded pre-trained model: "
                  f"{m.get('n_classes',0)} classes, "
                  f"{m.get('accuracy',0)*100:.1f}% accuracy")
        except Exception as e:
            print(f"  ✗ Could not load model: {e}")
    else:
        print(f"  ℹ  No pre-trained model found.")
        print(f"     Run: python seed_database.py   to train automatically")

# ─── Helpers ──────────────────────────────────────────────────────
def fig_to_b64(fig, dpi=120):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor(), edgecolor='none')
    buf.seek(0)
    s = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return s

def dark_style(fig, axes=None):
    bg, panel, grid_c = '#0d1117', '#161b22', '#21262d'
    txt = '#e6edf3'
    fig.patch.set_facecolor(bg)
    for ax in (axes or fig.get_axes()):
        ax.set_facecolor(panel)
        ax.tick_params(colors=txt, labelsize=9)
        ax.xaxis.label.set_color(txt)
        ax.yaxis.label.set_color(txt)
        if ax.get_title(): ax.title.set_color(txt)
        for s in ax.spines.values(): s.set_edgecolor(grid_c)
        ax.grid(True, color=grid_c, linewidth=0.5, alpha=0.8)

def normalize(arr):
    m = np.max(arr)
    return arr / m if m > 0 else arr

def get_common_2theta():
    return np.linspace(10, 80, 701)

def patterns_to_array():
    common = get_common_2theta()
    pats = state['database']['patterns']
    if not pats:
        return np.array([]), common
    return np.array([np.interp(common, p['2theta'], p['intensity']) for p in pats]), common

def extract_features(two_theta, intensity):
    two_theta = np.array(two_theta); intensity = np.array(intensity)
    norm_i = normalize(intensity)
    peaks, props = find_peaks(norm_i, prominence=0.05, distance=5, width=1)
    wd = peak_widths(norm_i, peaks, rel_height=0.5) if len(peaks)>0 else ([0],None,None,None)
    feats = {
        'n_peaks':         len(peaks),
        'max_intensity':   float(np.max(intensity)),
        'mean_intensity':  float(np.mean(intensity)),
        'std_intensity':   float(np.std(intensity)),
        'peak_density':    len(peaks)/max(two_theta[-1]-two_theta[0],1),
        'main_peak_pos':   float(two_theta[peaks[0]]) if len(peaks)>0 else 0,
        'main_peak_int':   float(intensity[peaks[0]]) if len(peaks)>0 else 0,
        'avg_peak_width':  float(np.mean(wd[0])) if len(peaks)>0 else 0,
        'intensity_range': float(np.ptp(intensity)),
        'skewness':        float(np.mean(((intensity-np.mean(intensity))/max(np.std(intensity),1e-9))**3)),
        'kurtosis':        float(np.mean(((intensity-np.mean(intensity))/max(np.std(intensity),1e-9))**4)-3),
    }
    for s,e in [(10,30),(30,50),(50,70)]:
        mask=(two_theta>=s)&(two_theta<=e)
        ri = intensity[mask] if np.any(mask) else np.array([0])
        feats[f'mean_{s}_{e}'] = float(np.mean(ri))
        feats[f'max_{s}_{e}']  = float(np.max(ri))
    return feats

def save_db_to_disk():
    with open(DB_PATH, "wb") as f:
        pickle.dump(state['database'], f)

def save_model_to_disk(model_data):
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)

# ─── CORS ─────────────────────────────────────────────────────────
@app.errorhandler(500)
def handle_500(e):
    import traceback
    traceback.print_exc()
    return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.errorhandler(Exception)
def handle_exception(e):
    import traceback
    traceback.print_exc()
    return jsonify({'error': str(e)}), 500

@app.after_request
def add_cors(r):
    r.headers['Access-Control-Allow-Origin'] = '*'
    r.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    r.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    return r

# ─── Status ───────────────────────────────────────────────────────
@app.route('/api/status')
def get_status():
    mm = state['model_meta']
    return jsonify({
        'has_data':           state['data'] is not None,
        'db_count':           len(state['database']['patterns']),
        'model_trained':      state['ml_models']['phase_identifier'] is not None,
        'has_anomaly_model':  state['ml_models']['anomaly_detector'] is not None,
        'has_similarity_pca': state['ml_models']['pca'] is not None,
        'has_peak_scorer':    state['ml_models']['peak_scorer'] is not None,
        'filename':           state['data']['filename'] if state['data'] else None,
        'model_meta':         mm,
        'has_pymatgen':       HAS_PYMATGEN,
        'has_mp':             HAS_MP,
        'db_on_disk':         DB_PATH.exists(),
        'model_on_disk':      MODEL_PATH.exists(),
    })

# ─── Upload ───────────────────────────────────────────────────────
@app.route('/api/upload', methods=['POST','OPTIONS'])
def upload_xrd():
    if request.method == 'OPTIONS': return jsonify({}), 200
    try:
        file = request.files.get('file')
        if not file: return jsonify({'error': 'No file provided'}), 400
        content = file.read().decode('utf-8')
        df = None
        for sep in [',', '	', ' ', ';']:
            try:
                df = pd.read_csv(StringIO(content), sep=sep, skip_blank_lines=True,
                                 comment='#', engine='python')
                df = df.dropna(how='all').select_dtypes(include=[np.number])
                if df.shape[1] >= 2: break
            except: continue
        if df is None or df.shape[1] < 2:
            return jsonify({'error': 'Could not parse file. Need 2theta and intensity columns.'}), 400
        two_theta = df.iloc[:,0].values.astype(float)
        intensity = df.iloc[:,1].values.astype(float)
        mask = np.isfinite(two_theta) & np.isfinite(intensity)
        two_theta, intensity = two_theta[mask], intensity[mask]
        state['data'] = {'2theta': two_theta.tolist(), 'intensity': intensity.tolist(), 'filename': file.filename}
        fig, ax = plt.subplots(figsize=(10,4))
        ax.plot(two_theta, intensity, color='#58a6ff', linewidth=1.2)
        ax.fill_between(two_theta, intensity, alpha=0.08, color='#58a6ff')
        ax.set_xlabel('2θ (degrees)'); ax.set_ylabel('Intensity (a.u.)')
        ax.set_title(f'XRD Pattern — {file.filename}')
        dark_style(fig)
        return jsonify({'success':True, 'n_points':len(two_theta),
                        'theta_range':[float(two_theta.min()),float(two_theta.max())],
                        'filename':file.filename, 'plot':fig_to_b64(fig)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ─── Demo ─────────────────────────────────────────────────────────
@app.route('/api/generate-demo', methods=['POST','OPTIONS'])
def generate_demo():
    if request.method == 'OPTIONS': return jsonify({}), 200
    body = request.get_json() or {}
    phase = body.get('phase', 'quartz')
    two_theta = np.linspace(10, 80, 700)
    intensity = np.random.normal(100, 15, len(two_theta))
    peaks_map = {
        'quartz':          [(20.8,3000,.3),(26.6,8000,.25),(36.5,4000,.3),(39.4,1500,.35),(42.4,2000,.3),(50.1,3500,.28),(59.9,1800,.32),(68.1,2500,.3)],
        'calcite':         [(23.1,2500,.3),(29.4,9000,.22),(31.4,1200,.35),(35.9,1800,.3),(39.4,1000,.4),(43.1,1500,.32),(47.5,1200,.35),(48.5,900,.37)],
        'hydroxyapatite':  [(25.9,7000,.35),(31.8,4500,.4),(32.2,5000,.38),(32.9,3500,.4),(34.1,2000,.42),(39.8,1500,.45),(46.7,2500,.4),(49.5,1800,.42)],
    }
    for c,h,w in peaks_map.get(phase, peaks_map['quartz']):
        intensity += h * np.exp(-0.5*((two_theta-c)/w)**2)
    intensity = np.maximum(intensity, 0)
    state['data'] = {'2theta':two_theta.tolist(),'intensity':intensity.tolist(),'filename':f'demo_{phase}.csv'}
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(two_theta, intensity, color='#58a6ff', linewidth=1.2)
    ax.fill_between(two_theta, intensity, alpha=0.08, color='#58a6ff')
    ax.set_xlabel('2θ (degrees)'); ax.set_ylabel('Intensity (a.u.)')
    ax.set_title(f'Synthetic XRD — {phase.capitalize()}')
    dark_style(fig)
    return jsonify({'success':True,'phase':phase,'n_points':len(two_theta),'plot':fig_to_b64(fig)})

# ─── Detect Peaks ─────────────────────────────────────────────────
@app.route('/api/detect-peaks', methods=['POST','OPTIONS'])
def detect_peaks_api():
    if request.method == 'OPTIONS': return jsonify({}), 200
    if state['data'] is None: return jsonify({'error':'No data loaded'}), 400
    body = request.get_json() or {}
    prominence = float(body.get('prominence', 0.1))
    distance   = int(body.get('distance', 5))
    smoothing  = bool(body.get('smoothing', False))
    two_theta  = np.array(state['data']['2theta'])
    intensity  = np.array(state['data']['intensity'])
    if smoothing:
        wl = min(51, len(intensity)//5*2+1)
        if wl > 5: intensity = savgol_filter(intensity, wl, 3)
    norm_i = normalize(intensity)
    peaks, props = find_peaks(norm_i, prominence=prominence, distance=distance, width=1)
    if len(peaks) == 0:
        return jsonify({'error':'No peaks detected. Try lowering prominence.'}), 400
    wd = peak_widths(norm_i, peaks, rel_height=0.5)
    peak_list = sorted([{
        '2theta':     float(two_theta[p]),
        'intensity':  float(intensity[p]),
        'prominence': float(props['prominences'][i]),
        'width':      float(wd[0][i]),
        'fwhm_left':  float(two_theta[min(int(wd[2][i]),len(two_theta)-1)]),
        'fwhm_right': float(two_theta[min(int(wd[3][i]),len(two_theta)-1)]),
    } for i,p in enumerate(peaks)], key=lambda x:-x['intensity'])
    fig, ax = plt.subplots(figsize=(11,5))
    ax.plot(two_theta, intensity, color='#58a6ff', linewidth=1.1, alpha=0.85, label='Pattern')
    ax.fill_between(two_theta, intensity, alpha=0.06, color='#58a6ff')
    ax.scatter([p['2theta'] for p in peak_list], [p['intensity'] for p in peak_list],
               color='#f85149', s=45, zorder=5, label=f'Peaks ({len(peaks)})')
    for p in peak_list[:10]:
        ax.annotate(f"{p['2theta']:.2f}°", xy=(p['2theta'],p['intensity']),
                    xytext=(0,12), textcoords='offset points',
                    ha='center', fontsize=7, color='#f0e68c',
                    arrowprops=dict(arrowstyle='-',color='#444',lw=0.5))
    ax.set_xlabel('2θ (degrees)'); ax.set_ylabel('Intensity (a.u.)')
    ax.set_title('Peak Detection Analysis')
    ax.legend(facecolor='#21262d', edgecolor='#444', labelcolor='#e6edf3', fontsize=9)
    dark_style(fig)
    # Enhance with ML peak scorer if available
    peak_scorer  = state['ml_models'].get('peak_scorer')
    peak_scaler_m = state['ml_models'].get('peak_scaler')
    ml_scores = None
    if peak_scorer is not None and peak_scaler_m is not None and len(peak_list) > 0:
        try:
            feat_mat = []
            for p in peak_list:
                idx = np.argmin(np.abs(two_theta - p['2theta']))
                win = norm_i[max(0,idx-3):idx+4]
                feat_mat.append([p['intensity']/max(np.max(intensity),1e-9),
                                  float(np.mean(win)), float(np.std(win)),
                                  p['intensity']/max(np.max(intensity),1e-9) - float(np.mean(win)),
                                  float(np.max(win)), p['2theta']])
            feat_arr = np.array(feat_mat)
            feat_s   = peak_scaler_m.transform(feat_arr)
            proba    = peak_scorer.predict_proba(feat_s)[:,1]
            ml_scores = proba.tolist()
            for j, p in enumerate(peak_list):
                p['ml_score'] = float(proba[j])
        except Exception:
            ml_scores = None

    return jsonify({'success':True,'n_peaks':len(peaks),'peaks':peak_list,
                    'ml_enhanced': ml_scores is not None, 'plot':fig_to_b64(fig)})

# ─── PCA ──────────────────────────────────────────────────────────
@app.route('/api/pca', methods=['POST','OPTIONS'])
def pca_api():
    if request.method == 'OPTIONS': return jsonify({}), 200
    patterns, common = patterns_to_array()
    if len(patterns) < 3: return jsonify({'error':'Need ≥3 database patterns for PCA'}), 400
    scaler = StandardScaler()
    X_s = scaler.fit_transform(patterns)
    pca = PCA(n_components=min(3,len(patterns)))
    X_p = pca.fit_transform(X_s)
    labels = state['database']['labels']
    ul = list(set(labels))
    cmap = plt.cm.tab20(np.linspace(0,1,len(ul)))
    cm = {l:cmap[i] for i,l in enumerate(ul)}
    fig, ax = plt.subplots(figsize=(8,6))
    for l in ul:
        idxs = [i for i,ll in enumerate(labels) if ll==l]
        ax.scatter(X_p[idxs,0], X_p[idxs,1], label=l, s=60, alpha=0.85, color=cm[l])
    if state['data']:
        q = np.interp(common, state['data']['2theta'], state['data']['intensity']).reshape(1,-1)
        qp = pca.transform(scaler.transform(q))
        ax.scatter(qp[0,0], qp[0,1], marker='*', s=250, color='#c8922a', zorder=10, label='★ Current')
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title('PCA — Pattern Space')
    ax.legend(facecolor='#21262d', edgecolor='#444', labelcolor='#e6edf3', fontsize=8, ncol=2)
    dark_style(fig)
    return jsonify({'success':True,
                    'explained_variance':[float(v) for v in pca.explained_variance_ratio_],
                    'plot':fig_to_b64(fig)})

# ─── Train ────────────────────────────────────────────────────────
@app.route('/api/train', methods=['POST','OPTIONS'])
def train_model():
    if request.method == 'OPTIONS': return jsonify({}), 200
    db = state['database']
    if len(db['patterns']) < 4:
        return jsonify({'error':'Need ≥4 patterns in database to train'}), 400
    body = request.get_json() or {}
    model_type = body.get('model_type', 'random_forest')
    X, y, feature_names = [], [], None
    for pattern, label in zip(db['patterns'], db['labels']):
        feats = extract_features(np.array(pattern['2theta']), np.array(pattern['intensity']))
        if feature_names is None: feature_names = list(feats.keys())
        X.append(list(feats.values()))
        y.append(label)
    X = np.array(X); y = np.array(y)
    unique_labels = np.unique(y)
    if len(unique_labels) < 2:
        return jsonify({'error':'Need ≥2 different labels to train classifier'}), 400
    le = {l:i for i,l in enumerate(unique_labels)}
    y_enc = np.array([le[l] for l in y])
    scaler = StandardScaler(); X_s = scaler.fit_transform(X)
    if len(X) > 5:
        Xtr,Xte,ytr,yte = train_test_split(X_s, y_enc, test_size=0.2, random_state=42)
    else:
        Xtr,Xte,ytr,yte = X_s,X_s,y_enc,y_enc
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1) \
            if model_type=='random_forest' else \
            MLPClassifier(hidden_layer_sizes=(100,50), max_iter=1000, random_state=42)
    model.fit(Xtr, ytr)
    accuracy = float(np.mean(model.predict(Xte)==yte))
    rev = {v:k for k,v in le.items()}
    report = classification_report([rev[y] for y in yte],[rev[y] for y in model.predict(Xte)],
                                   output_dict=True, zero_division=0)
    # Anomaly
    pats_arr, _ = patterns_to_array()
    anom_scaler = StandardScaler(); Xa = anom_scaler.fit_transform(pats_arr)
    anom = IsolationForest(contamination=0.05, random_state=42); anom.fit(Xa)
    # Store
    state['ml_models'].update({'phase_identifier':model,'scaler':scaler,
        'label_encoder':le,'feature_names':feature_names,
        'anomaly_detector':anom,'anomaly_scaler':anom_scaler})
    state['model_meta'] = {'accuracy':accuracy,'n_classes':len(unique_labels),
        'classes':unique_labels.tolist(),'trained_at':datetime.now().isoformat(),
        'n_patterns':len(y)}
    # Persist to disk
    save_model_to_disk({**state['ml_models'], **state['model_meta']})
    # Feature importance plot
    plots = {}
    if isinstance(model, RandomForestClassifier):
        imp = model.feature_importances_
        idx = np.argsort(imp)[-10:]
        fnames = [feature_names[i] for i in idx]
        fvals  = imp[idx]
        fig, ax = plt.subplots(figsize=(8,5))
        ax.barh(fnames, fvals, color='#c8922a', alpha=0.85)
        ax.set_xlabel('Importance'); ax.set_title('Feature Importance (Top 10)')
        dark_style(fig); plots['feature_importance'] = fig_to_b64(fig)
    return jsonify({'success':True,'accuracy':accuracy,'n_classes':len(unique_labels),
                    'classes':unique_labels.tolist(),'report':report,'plots':plots})

# ─── Predict ──────────────────────────────────────────────────────
@app.route('/api/predict', methods=['POST','OPTIONS'])
def predict():
    if request.method == 'OPTIONS': return jsonify({}), 200
    if state['data'] is None: return jsonify({'error':'No data loaded'}), 400
    if state['ml_models']['phase_identifier'] is None:
        return jsonify({'error':'Model not trained — run seed_database.py or train in the app'}), 400
    two_theta = np.array(state['data']['2theta'])
    intensity  = np.array(state['data']['intensity'])
    feats = extract_features(two_theta, intensity)
    X = np.array([list(feats.values())])
    X_s = state['ml_models']['scaler'].transform(X)
    model = state['ml_models']['phase_identifier']
    rev = {v:k for k,v in state['ml_models']['label_encoder'].items()}
    if hasattr(model,'predict_proba'):
        proba = model.predict_proba(X_s)[0]
        top = np.argsort(proba)[-min(5,len(proba)):][::-1]
        preds = [{'phase':rev[i],'confidence':float(proba[i])} for i in top]
    else:
        p = int(model.predict(X_s)[0])
        preds = [{'phase':rev[p],'confidence':1.0}]
    # Confidence chart
    fig, ax = plt.subplots(figsize=(7,4))
    ps = [p['phase'] for p in preds]
    cs = [p['confidence']*100 for p in preds]
    colors = ['#c8922a' if i==0 else '#3d8b5e' for i in range(len(ps))]
    ax.barh(ps[::-1], cs[::-1], color=colors[::-1], alpha=0.85)
    ax.set_xlabel('Confidence (%)'); ax.set_xlim(0,105)
    ax.set_title('Phase Identification')
    for i,(p,c) in enumerate(zip(ps[::-1],cs[::-1])):
        ax.text(c+1,i,f'{c:.1f}%',va='center',color='#e6edf3',fontsize=9)
    dark_style(fig)
    return jsonify({'success':True,'predictions':preds,'plot':fig_to_b64(fig)})

# ─── Pattern Match ────────────────────────────────────────────────
@app.route('/api/find-matches', methods=['POST','OPTIONS'])
def find_matches():
    if request.method == 'OPTIONS': return jsonify({}), 200
    if state['data'] is None: return jsonify({'error':'No data loaded'}), 400
    if not state['database']['patterns']: return jsonify({'error':'Database is empty'}), 400
    body = request.get_json() or {}
    method = body.get('method','correlation')
    top_k  = int(body.get('top_k', 5))
    common = get_common_2theta()
    db_pats, _ = patterns_to_array()
    query = np.interp(common, state['data']['2theta'], state['data']['intensity'])
    qn = normalize(query)
    db_n = db_pats / np.maximum(np.max(db_pats, axis=1, keepdims=True), 1e-9)

    # Use PCA-based similarity if model available (faster + more accurate)
    pca  = state['ml_models'].get('pca')
    pca_scaler = state['ml_models'].get('pca_scaler')
    pca_emb    = state['ml_models'].get('pca_embeddings')

    if pca is not None and pca_scaler is not None and pca_emb is not None and method == 'pca':
        q_fp = qn.reshape(1,-1)
        q_scaled = pca_scaler.transform(q_fp)
        q_emb = pca.transform(q_scaled)[0]
        sims = []
        for i, emb in enumerate(pca_emb):
            dot = np.dot(q_emb, emb)
            denom = np.linalg.norm(q_emb) * np.linalg.norm(emb)
            s = float(dot / denom) if denom > 0 else 0
            sims.append({'rank':0,'label':state['database']['labels'][i],
                         'similarity':s,'metadata':state['database']['metadata'][i]})
    else:
        sims = []
        for i, dp in enumerate(db_n):
            if method=='correlation':
                corr = np.corrcoef(qn, dp)
                s = float(corr[0,1]) if corr.shape == (2,2) else 0
            elif method=='cosine':
                d = np.linalg.norm(qn)*np.linalg.norm(dp)
                s = float(np.dot(qn,dp)/d) if d>0 else 0
            elif method=='pca':
                d = np.linalg.norm(qn - dp)
                s = float(1/(1+d))
            else:
                d = np.linalg.norm(qn - dp)
                s = float(1/(1+d))
            sims.append({'rank':0,'label':state['database']['labels'][i],
                         'similarity':s,'metadata':state['database']['metadata'][i]})

    sims.sort(key=lambda x:-x['similarity'])
    matches = sims[:top_k]
    for i,m in enumerate(matches): m['rank']=i+1
    # Overlay plot
    fig, ax = plt.subplots(figsize=(11,5))
    ax.plot(common, qn, color='#58a6ff', linewidth=1.5, label='Query', zorder=5)
    colors_m = ['#c8922a','#3d8b5e','#8b5cf6','#f59e0b','#ec4899']
    for i,m in enumerate(matches[:3]):
        idx = state['database']['labels'].index(m['label'])
        ax.plot(common, db_n[idx], color=colors_m[i], linewidth=0.9, alpha=0.7,
                label=f"{m['label']} ({m['similarity']:.3f})", linestyle='--')
    ax.set_xlabel('2θ (degrees)'); ax.set_ylabel('Normalized Intensity')
    ax.set_title('Pattern Matching — Top Matches')
    ax.legend(facecolor='#21262d', edgecolor='#444', labelcolor='#e6edf3', fontsize=8)
    dark_style(fig)
    return jsonify({'success':True,'matches':matches,'plot':fig_to_b64(fig)})

# ─── Anomaly ──────────────────────────────────────────────────────
@app.route('/api/detect-anomaly', methods=['POST','OPTIONS'])
def detect_anomaly():
    if request.method == 'OPTIONS': return jsonify({}), 200
    if state['data'] is None: return jsonify({'error':'No data loaded'}), 400
    if state['ml_models']['anomaly_detector'] is None:
        return jsonify({'error':'Train a model first to enable anomaly detection'}), 400
    common = get_common_2theta()
    q = np.interp(common, state['data']['2theta'], state['data']['intensity']).reshape(1,-1)
    Xs = state['ml_models']['anomaly_scaler'].transform(q)
    pred  = state['ml_models']['anomaly_detector'].predict(Xs)[0]
    score = float(state['ml_models']['anomaly_detector'].score_samples(Xs)[0])
    is_anom = pred == -1
    # Distribution plot
    db_pats, _ = patterns_to_array()
    fig, ax = plt.subplots(figsize=(8,4))
    if len(db_pats) > 0:
        db_s = state['ml_models']['anomaly_scaler'].transform(db_pats)
        db_sc = state['ml_models']['anomaly_detector'].score_samples(db_s)
        ax.hist(db_sc, bins=20, color='#3d8b5e', alpha=0.7, label='Database Patterns')
    ax.axvline(score, color='#f85149' if is_anom else '#c8922a',
               linewidth=2, linestyle='--', label=f'Current ({score:.3f})')
    ax.set_xlabel('Anomaly Score'); ax.set_ylabel('Count')
    ax.set_title('Anomaly Score Distribution')
    ax.legend(facecolor='#21262d', edgecolor='#444', labelcolor='#e6edf3', fontsize=9)
    dark_style(fig)
    return jsonify({'success':True,'is_anomaly':bool(is_anom),'score':score,'plot':fig_to_b64(fig)})

# ─── Database CRUD ────────────────────────────────────────────────
@app.route('/api/database/add', methods=['POST','OPTIONS'])
def db_add():
    if request.method == 'OPTIONS': return jsonify({}), 200
    if state['data'] is None: return jsonify({'error':'No data loaded'}), 400
    body = request.get_json() or {}
    label = body.get('label','').strip()
    if not label: return jsonify({'error':'Label required'}), 400
    state['database']['patterns'].append({'2theta':state['data']['2theta'],'intensity':state['data']['intensity']})
    state['database']['labels'].append(label)
    state['database']['metadata'].append({'date':datetime.now().isoformat(),'filename':state['data'].get('filename',''),'source':'user'})
    save_db_to_disk()
    return jsonify({'success':True,'db_count':len(state['database']['patterns'])})

@app.route('/api/database/stats')
def db_stats():
    labels = state['database']['labels']
    counts = Counter(labels)
    # Group by source
    sources = Counter(m.get('source','user') for m in state['database']['metadata'])
    return jsonify({'total':len(labels),'by_label':dict(counts),
                    'unique_phases':len(counts),'by_source':dict(sources)})

@app.route('/api/database/clear', methods=['POST','OPTIONS'])
def db_clear():
    if request.method == 'OPTIONS': return jsonify({}), 200
    state['database'] = {'patterns':[],'labels':[],'metadata':[]}
    state['ml_models'] = {k:None for k in state['ml_models']}
    state['model_meta'] = {}
    if DB_PATH.exists(): DB_PATH.unlink()
    if MODEL_PATH.exists(): MODEL_PATH.unlink()
    return jsonify({'success':True})

@app.route('/api/database/export')
def db_export():
    data = {**state['database'],
            'exported_at':datetime.now().isoformat(),
            'model_meta':state['model_meta']}
    return jsonify(data)

@app.route('/api/database/import', methods=['POST','OPTIONS'])
def db_import():
    if request.method == 'OPTIONS': return jsonify({}), 200
    data = request.get_json()
    pats, labels, meta = data.get('patterns',[]), data.get('labels',[]), data.get('metadata',[])
    count = min(len(pats), len(labels))
    for i in range(count):
        state['database']['patterns'].append(pats[i])
        state['database']['labels'].append(labels[i])
        state['database']['metadata'].append(meta[i] if i<len(meta) else {})
    save_db_to_disk()
    return jsonify({'success':True,'imported':count})

# ─── Live COD Query ───────────────────────────────────────────────
@app.route('/api/query/cod', methods=['POST','OPTIONS'])
def query_cod():
    """Query the Crystallography Open Database in real time."""
    if request.method == 'OPTIONS': return jsonify({}), 200
    if not HAS_PYMATGEN:
        return jsonify({'error':'pymatgen not installed. Run: pip install pymatgen'}), 400
    body = request.get_json() or {}
    formula = body.get('formula','').strip()
    if not formula: return jsonify({'error':'Formula required'}), 400
    try:
        import requests as req, tempfile
        from pymatgen.core.structure import Structure
        from pymatgen.analysis.diffraction.xrd import XRDCalculator
        params = {'formula': formula, 'format':'json'}
        r = req.get('https://www.crystallography.net/cod/result', params=params, timeout=20)
        entries = r.json() if r.status_code==200 else []
        if not entries: return jsonify({'error':f'No COD entries found for {formula}'}), 404
        added = 0
        results_info = []
        calc = XRDCalculator()
        for entry in entries[:5]:
            cod_id = entry.get('file') or entry.get('cod_id')
            if not cod_id: continue
            cif_url = f"https://www.crystallography.net/cod/{cod_id}.cif"
            cif_r = req.get(cif_url, timeout=20)
            if cif_r.status_code != 200: continue
            with tempfile.NamedTemporaryFile(mode='w', suffix='.cif', delete=False) as tmp:
                tmp.write(cif_r.text); tmp_path = tmp.name
            try:
                structure = Structure.from_file(tmp_path)
                pattern = calc.get_pattern(structure)
                label = body.get('label', formula)
                state['database']['patterns'].append({'2theta':list(pattern.x),'intensity':list(pattern.y)})
                state['database']['labels'].append(label)
                state['database']['metadata'].append({
                    'source':'COD','cod_id':str(cod_id),
                    'formula':formula,'space_group':entry.get('sg','?'),
                    'data_type':'theoretical','date':datetime.now().isoformat()})
                results_info.append({'cod_id':str(cod_id),'space_group':entry.get('sg','?'),'n_peaks':len(pattern.x)})
                added += 1
            except Exception as e:
                results_info.append({'cod_id':str(cod_id),'error':str(e)})
            finally:
                os.unlink(tmp_path)
        save_db_to_disk()
        return jsonify({'success':True,'added':added,'results':results_info,'db_count':len(state['database']['patterns'])})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error':str(e)}), 500

# ─── Live MP Query ────────────────────────────────────────────────
@app.route('/api/query/mp', methods=['POST','OPTIONS'])
def query_mp():
    """Query Materials Project for XRD patterns."""
    if request.method == 'OPTIONS': return jsonify({}), 200
    if not HAS_MP:
        return jsonify({'error':'mp-api not installed. Run: pip install mp-api'}), 400
    body = request.get_json() or {}
    formula = body.get('formula','').strip()
    api_key = body.get('api_key','').strip()
    if not formula: return jsonify({'error':'Formula required'}), 400
    if not api_key: return jsonify({'error':'Materials Project API key required'}), 400
    try:
        with MPRester(api_key) as mpr:
            docs = mpr.materials.search(formula=formula, fields=["material_id","formula_pretty","symmetry","xrd"])
        added = 0; results_info = []
        label = body.get('label', formula)
        for doc in docs[:5]:
            xrd_data = (doc.xrd or {}).get('Cu')
            if not xrd_data: continue
            two_theta = [p[0] for p in xrd_data.pattern]
            intensity  = [p[1] for p in xrd_data.pattern]
            if len(two_theta) < 3: continue
            state['database']['patterns'].append({'2theta':two_theta,'intensity':intensity})
            state['database']['labels'].append(label)
            state['database']['metadata'].append({
                'source':'Materials Project','mp_id':doc.material_id,
                'formula':doc.formula_pretty,
                'space_group':doc.symmetry.symbol if doc.symmetry else '?',
                'data_type':'computed','date':datetime.now().isoformat()})
            results_info.append({'mp_id':doc.material_id,'n_peaks':len(two_theta)})
            added += 1
        save_db_to_disk()
        return jsonify({'success':True,'added':added,'results':results_info,'db_count':len(state['database']['patterns'])})
    except Exception as e:
        return jsonify({'error':str(e)}), 500


# ─── CIF + XRDML Analysis ─────────────────────────────────────────
def parse_xrdml(file_content):
    """Parse PANalytical XRDML format (XML). Returns (two_theta, intensity)."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(file_content)
    except ET.ParseError as e:
        raise ValueError(f"Invalid XRDML XML: {e}")

    def strip_ns(tag):
        return tag.split('}')[-1] if '}' in tag else tag

    def find_all(node, tag):
        return [c for c in node.iter() if strip_ns(c.tag) == tag]

    intensity_nodes = find_all(root, 'intensities')
    if not intensity_nodes:
        raise ValueError("No <intensities> element found in XRDML file.")
    raw_counts = intensity_nodes[0].text.strip().split()
    intensity = np.array([float(x) for x in raw_counts])

    # Try to get 2theta range from startPosition/endPosition
    pos_nodes = find_all(root, 'positions')
    start_2t = end_2t = None
    for pn in pos_nodes:
        axis = pn.get('axis','')
        if '2Theta' in axis or 'Theta' in axis or '2theta' in axis:
            sp = find_all(pn, 'startPosition')
            ep = find_all(pn, 'endPosition')
            if sp and ep:
                start_2t = float(sp[0].text.strip())
                end_2t   = float(ep[0].text.strip())
                break

    # Fallback: listPositions
    if start_2t is None:
        list_pos = find_all(root, 'listPositions')
        if list_pos:
            vals = [float(x) for x in list_pos[0].text.strip().split()]
            if len(vals) == len(intensity):
                two_theta = np.array(vals)
                return two_theta, intensity

    if start_2t is None:
        raise ValueError("Could not determine 2theta range from XRDML file.")

    two_theta = np.linspace(start_2t, end_2t, len(intensity))

    ct_nodes = find_all(root, 'commonCountingTime')
    if ct_nodes:
        try:
            ct = float(ct_nodes[0].text.strip())
            if ct > 0:
                intensity = intensity / ct
        except Exception:
            pass

    mask = np.isfinite(two_theta) & np.isfinite(intensity) & (intensity >= 0)
    return two_theta[mask], intensity[mask]


def compute_theoretical_from_cif(cif_content):
    """Compute theoretical XRD pattern from CIF content using pymatgen."""
    if not HAS_PYMATGEN:
        raise RuntimeError("pymatgen not installed. Run: pip install pymatgen")
    import tempfile
    from pymatgen.core.structure import Structure
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    with tempfile.NamedTemporaryFile(mode='w', suffix='.cif', delete=False,
                                     encoding='utf-8', errors='ignore') as tmp:
        tmp.write(cif_content); tmp_path = tmp.name
    try:
        structure = Structure.from_file(tmp_path)
        calc = XRDCalculator(wavelength='CuKa')
        pattern = calc.get_pattern(structure)
        hkl_list = []
        for hkl_grp in pattern.hkls:
            best = max(hkl_grp, key=lambda h: h['multiplicity'])
            hkl_list.append(best['hkl'])
        return {
            'two_theta':   np.array(pattern.x),
            'intensity':   np.array(pattern.y),
            'hkls':        hkl_list,
            'formula':     structure.composition.reduced_formula,
            'space_group': str(structure.get_space_group_info()),
            'n_atoms':     len(structure),
        }
    finally:
        os.unlink(tmp_path)


def match_peaks_cif(exp_2t, exp_int, theo_2t, theo_int, theo_hkls, tolerance=0.3):
    """Match experimental peaks against theoretical positions."""
    norm_exp = exp_int / max(np.max(exp_int), 1e-9)
    exp_peak_idx, _ = find_peaks(norm_exp, prominence=0.03, distance=5)
    exp_peak_2t  = exp_2t[exp_peak_idx]
    exp_peak_int = exp_int[exp_peak_idx]

    theo_sort  = np.argsort(theo_int)[::-1]
    theo_2t_s  = theo_2t[theo_sort]
    theo_int_s = theo_int[theo_sort]
    theo_hkl_s = [theo_hkls[i] for i in theo_sort] if theo_hkls else [None]*len(theo_2t)

    matched, unmatched_theo, used_exp = [], [], set()
    for t2, ti, hkl in zip(theo_2t_s, theo_int_s, theo_hkl_s):
        diffs = np.abs(exp_peak_2t - t2)
        cands = [(d,j) for j,d in enumerate(diffs) if d <= tolerance and j not in used_exp]
        hkl_str = f"({int(hkl[0])} {int(hkl[1])} {int(hkl[2])})" if hkl is not None else '?'
        if cands:
            bd, bj = min(cands, key=lambda x: x[0])
            used_exp.add(bj)
            matched.append({'theo_2theta':float(t2),'exp_2theta':float(exp_peak_2t[bj]),
                'delta_2theta':float(exp_peak_2t[bj]-t2),'theo_intensity':float(ti),
                'exp_intensity':float(exp_peak_int[bj]),'hkl':list(hkl) if hkl else None,
                'hkl_str':hkl_str})
        else:
            unmatched_theo.append({'theo_2theta':float(t2),'theo_intensity':float(ti),
                'hkl':list(hkl) if hkl else None,'hkl_str':hkl_str})

    n_top = min(20, len(theo_2t_s))
    match_pct = (len(matched) / max(n_top, 1)) * 100
    total_ti  = float(np.sum(theo_int_s[:n_top]))
    matched_ti = sum(m['theo_intensity'] for m in matched[:n_top])
    w_match_pct = (matched_ti / max(total_ti, 1e-9)) * 100
    return {'matched':matched,'unmatched_theoretical':unmatched_theo,
            'n_exp_peaks':len(exp_peak_idx),'n_theo_peaks':len(theo_2t),
            'n_matched':len(matched),'match_pct':round(match_pct,1),
            'weighted_match_pct':round(w_match_pct,1),
            'exp_peaks_2t':exp_peak_2t.tolist(),'exp_peaks_int':exp_peak_int.tolist()}


def make_cif_plot(exp_2t, exp_int, theo_2t, theo_int, match_result,
                  formula, match_pct, filename='', high_res=False):
    """Generate overlay comparison plot, return base64 PNG."""
    dpi = 200 if high_res else 120
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8),
                                   gridspec_kw={'height_ratios':[3,1],'hspace':0.38})
    norm_exp  = exp_int  / max(np.max(exp_int),  1e-9)
    norm_theo = theo_int / max(np.max(theo_int), 1e-9)

    ax1.plot(exp_2t, norm_exp, color='#58a6ff', linewidth=1.3, alpha=0.9,
             label=f'Experimental ({filename})', zorder=3)
    ax1.fill_between(exp_2t, norm_exp, alpha=0.06, color='#58a6ff')
    for t2, ti in zip(theo_2t, norm_theo):
        ax1.vlines(t2, 0, ti*0.9, color='#f85149', linewidth=1.0, alpha=0.7, zorder=2)
    ax1.plot([], [], color='#f85149', linewidth=1.5, label=f'Reference CIF ({formula})')
    for m in match_result['matched']:
        ax1.axvline(m['exp_2theta'], color='#3fb950', linewidth=0.8, alpha=0.45, linestyle='--')
    top8 = sorted(match_result['matched'], key=lambda x:-x['theo_intensity'])[:8]
    for m in top8:
        y_pos = float(np.interp(m['exp_2theta'], exp_2t, norm_exp)) + 0.05
        ax1.annotate(m['hkl_str'], xy=(m['exp_2theta'], y_pos),
                     fontsize=6.5, ha='center', color='#e3b341',
                     fontweight='600', fontfamily='monospace')
    ax1.set_xlim(exp_2t[0], exp_2t[-1]); ax1.set_ylim(-0.05, 1.3)
    ax1.set_xlabel('2θ (degrees)', fontsize=11); ax1.set_ylabel('Normalized Intensity', fontsize=11)
    ax1.set_title(f'XRD vs CIF Reference  |  Match: {match_pct}%  |  '
                  f'{match_result["n_matched"]}/{match_result["n_theo_peaks"]} peaks identified',
                  fontsize=11, fontweight='700', pad=12)
    ax1.legend(loc='upper right', facecolor='#21262d', edgecolor='#444',
               labelcolor='#e6edf3', fontsize=9)

    if match_result['matched']:
        theo_pos = [m['theo_2theta']  for m in match_result['matched']]
        deltas   = [m['delta_2theta'] for m in match_result['matched']]
        col_d = ['#3fb950' if abs(d)<0.1 else '#e3b341' if abs(d)<0.2 else '#f85149' for d in deltas]
        ax2.bar(theo_pos, deltas, width=0.2, color=col_d, alpha=0.85)
        ax2.axhline(0, color='#58a6ff', linewidth=0.8)
        ax2.axhline( 0.3, color='#f85149', linewidth=0.6, linestyle=':', alpha=0.6)
        ax2.axhline(-0.3, color='#f85149', linewidth=0.6, linestyle=':', alpha=0.6)
        ax2.set_xlim(exp_2t[0], exp_2t[-1])
        ax2.set_xlabel('2θ (degrees)', fontsize=10); ax2.set_ylabel('Δ2θ (°)', fontsize=10)
        ax2.set_title('Peak Residuals  (green < 0.1°  yellow < 0.2°  red > 0.2°)', fontsize=9)
    dark_style(fig, [ax1, ax2])
    return fig_to_b64(fig, dpi=dpi)


@app.route('/api/analyze-cif-xrdml', methods=['POST','OPTIONS'])
def analyze_cif_xrdml():
    """Accept XRDML+CIF, match peaks, return hkl table + match % + plot."""
    if request.method == 'OPTIONS': return jsonify({}), 200
    tolerance = float(request.form.get('tolerance', 0.3))

    # Parse experimental file
    xfile = request.files.get('xrdml_file')
    if not xfile: return jsonify({'error':'No experimental file uploaded'}), 400
    try:
        raw = xfile.read(); fname = xfile.filename or ''
        ext = fname.lower().rsplit('.',1)[-1] if '.' in fname else ''
        if ext == 'xrdml':
            exp_2t, exp_int = parse_xrdml(raw.decode('utf-8','ignore'))
        else:
            df = None
            for sep in [',', '	', ' ', ';']:
                try:
                    df = pd.read_csv(StringIO(raw.decode('utf-8','ignore')), sep=sep,
                                     skip_blank_lines=True, comment='#',
                                     header=None, engine='python')
                    df = df.select_dtypes(include=[np.number]).dropna()
                    if df.shape[1] >= 2: break
                except Exception: continue
            if df is None or df.shape[1] < 2:
                return jsonify({'error':'Cannot parse experimental file. Use XRDML or two-column CSV/TXT.'}), 400
            exp_2t  = df.iloc[:,0].values.astype(float)
            exp_int = df.iloc[:,1].values.astype(float)
            mask = np.isfinite(exp_2t) & np.isfinite(exp_int) & (exp_int>=0)
            exp_2t, exp_int = exp_2t[mask], exp_int[mask]
    except Exception as e:
        return jsonify({'error': f'Experimental file error: {e}'}), 400
    if len(exp_2t) < 10:
        return jsonify({'error': 'Too few data points in experimental file (< 10)'}), 400

    # Parse CIF
    cfile = request.files.get('cif_file')
    if not cfile: return jsonify({'error':'No CIF file uploaded'}), 400
    if not HAS_PYMATGEN:
        return jsonify({'error':'pymatgen not installed. Run: pip install pymatgen'}), 400
    try:
        cif_content = cfile.read().decode('utf-8','ignore')
        theo = compute_theoretical_from_cif(cif_content)
    except Exception as e:
        return jsonify({'error': f'CIF error: {e}'}), 400

    # Match + plot — all inside try/except so errors return JSON not HTML
    try:
        result = match_peaks_cif(exp_2t, exp_int, theo['two_theta'],
                                  theo['intensity'], theo['hkls'], tolerance)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': f'Matching error: {e}'}), 400

    try:
        plot = make_cif_plot(exp_2t, exp_int, theo['two_theta'], theo['intensity'],
                             result, theo['formula'], result['match_pct'], fname)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': f'Plot error: {e}'}), 500

    try:
        state['last_cif_analysis'] = {
            'exp_2t': exp_2t.tolist(), 'exp_int': exp_int.tolist(),
            'theo_2t': theo['two_theta'].tolist(), 'theo_int': theo['intensity'].tolist(),
            'result': result, 'formula': theo['formula'], 'filename': fname,
        }
    except Exception:
        pass

    return jsonify({
        'success':           True,
        'match_pct':         result['match_pct'],
        'weighted_match_pct':result['weighted_match_pct'],
        'n_matched':         result['n_matched'],
        'n_theo_peaks':      result['n_theo_peaks'],
        'n_exp_peaks':       result['n_exp_peaks'],
        'formula':           theo['formula'],
        'space_group':       theo['space_group'],
        'matched_peaks':     result['matched'],
        'unmatched_peaks':   result['unmatched_theoretical'],
        'plot':              plot,
    })


@app.route('/api/export-cif-plot', methods=['GET','POST','OPTIONS'])
def export_cif_plot():
    """Return high-res PNG of last CIF analysis for download."""
    if request.method == 'OPTIONS': return jsonify({}), 200
    from flask import send_file
    ca = state.get('last_cif_analysis')
    if not ca: return jsonify({'error':'No analysis to export yet'}), 400
    plot_b64 = make_cif_plot(
        np.array(ca['exp_2t']), np.array(ca['exp_int']),
        np.array(ca['theo_2t']), np.array(ca['theo_int']),
        ca['result'], ca['formula'], ca['result']['match_pct'],
        ca['filename'], high_res=True)
    buf = BytesIO(base64.b64decode(plot_b64)); buf.seek(0)
    ts  = datetime.now().strftime('%Y%m%d_%H%M%S')
    return send_file(buf, mimetype='image/png', as_attachment=True,
                     download_name=f'ANVI_CIF_Analysis_{ts}.png')


# ─── Capabilities ─────────────────────────────────────────────────
@app.route('/api/capabilities')
def capabilities():
    return jsonify({
        'pymatgen': HAS_PYMATGEN,
        'mp_api':   HAS_MP,
        'db_file':  str(DB_PATH),
        'model_file': str(MODEL_PATH),
        'db_exists':    DB_PATH.exists(),
        'model_exists': MODEL_PATH.exists(),
    })

# ─── Routes ───────────────────────────────────────────────────────
@app.route('/')
def index():
    # Absolute path so it works no matter what directory you launch from
    return send_from_directory(str(SCRIPT_DIR / 'templates'), 'index.html')

@app.route('/health')
def health():
    return jsonify({'status':'ok','timestamp':datetime.now().isoformat()})

# ─── Startup (module-level so it runs on both import AND direct run) ──
# Bug fix: must NOT be inside __main__ block — run.py does "from app import app"
# which skips __main__, so database was never loading when launched via run.py
os.makedirs(str(SCRIPT_DIR / 'templates'), exist_ok=True)
os.makedirs(str(SCRIPT_DIR / 'static'), exist_ok=True)
print("\n" + "═"*52)
print("  XRD·AI — Starting Server")
print("═"*52)
load_persisted_data()
print("═"*52)

# ─── Main ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5050))
    print(f"\n  Server → http://localhost:{port}\n")
    app.run(debug=False, port=port, host='0.0.0.0')
