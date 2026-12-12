# ANVI Repository Audit

## Scope

This audit covers the repository state at commit `853e75728cfd7e4ffa476e34a604dd74c41a90b0`. The audit distinguishes implemented behavior from README claims and does not infer functionality that is absent from source.

## Repository contents

The repository contains:

- `app.py`: Flask backend and analytical logic
- `train_real.py`: data acquisition and offline model-training pipeline
- `run.py`: local launcher and dependency bootstrapper
- `templates/index.html`: single-file frontend
- `requirements.txt`
- `Procfile`
- `xrd_database.pkl`
- `xrd_model.pkl`
- `code.txt`
- `.gitignore`

README-listed `seed_database.py` and `MASTER_PROMPT.md` are not present in the audited tree.

## Endpoint inventory

The backend defines 21 Flask routes. See `endpoint_inventory.csv`.

## Scientific findings

### Peak detection and FWHM

The endpoint uses `scipy.signal.find_peaks` and `peak_widths`. Returned `width` is the width in samples produced by SciPy, not a physical width in degrees 2theta. The left/right FWHM coordinates are produced after integer truncation of fractional intersection indices. Consequently, reported width is acquisition-step dependent and loses sub-sample information.

Peak positions are sample-grid positions; no parametric peak-centre fit is performed.

### Feature extraction

`main_peak_pos` and `main_peak_int` use `peaks[0]`, which is the first detected peak in angular order, not necessarily the strongest peak. `avg_peak_width` is likewise measured in samples.

### Interpolation

Reference fingerprints use a fixed common grid of 10-80 degrees with 701 samples (0.1 degree nominal spacing). This can resample or truncate patterns and should be explicitly tested against different acquisition step sizes and angular ranges.

### Classification validation

The online training endpoint uses `train_test_split` without a grouping variable. If related spectra or perturbations of one parent structure occur in both subsets, reported accuracy may be optimistic. Small datasets with five or fewer patterns are evaluated on their training data.

### Probability interpretation

`predict_proba` outputs are returned and visualized as "confidence". No calibration procedure or calibration metric is implemented.

### Pattern matching

Correlation, cosine similarity, and PCA-based matching are implemented. The plotting code resolves a matched label back to the first database index with that label, which can display the wrong trace if multiple entries share the same label.

### Anomaly detection

Isolation Forest is trained on the complete fingerprint database using a fixed contamination assumption. The application does not define a scientifically independent out-of-distribution test set.

### CIF/XRDML comparison

The theoretical pattern is generated with pymatgen Cu Ka radiation. Experimental peaks are found using fixed prominence and sample-distance thresholds. The default matching tolerance is 0.3 degrees. Matching is one-to-one on the experimental side but is greedily ordered by theoretical intensity, so its result can depend on the ordering of candidate theoretical reflections.

### Materials Project

The runtime imports `mp_api.client.MPRester`, but `mp-api` is not included in `requirements.txt`. The application accepts an API key in a request body; the validation framework will instead use environment variables and an independent dataset construction pipeline.

### Serialized models and database

The repository includes `xrd_model.pkl` and `xrd_database.pkl`. Their presence alone does not establish provenance, training-set composition, library versions, or independent validation. Publication claims should be traceable to machine-readable manifests and reproducible training commands.

### Error handling and security/reproducibility concerns

- A hard-coded Flask secret key is present.
- CORS is set to wildcard.
- Broad exception handlers can suppress peak-scorer failures.
- Global mutable state is used for the current pattern and models.
- Pickle loading is trusted and therefore assumes repository-controlled artifacts.
- Runtime dependency installation in `run.py` reduces environment reproducibility.
- Version ranges are broad rather than locked.

## README implementation inconsistencies

1. README lists `seed_database.py` and `MASTER_PROMPT.md`; they are absent.
2. README advertises a 500-tree phase identifier; the online `/api/train` endpoint creates a 200-tree Random Forest.
3. README describes "confidence percentages"; no calibration is implemented.
4. README advertises Materials Project support, but `mp-api` is not pinned in requirements.
5. README describes RRUFF-trained real-data performance, but the committed pickle artifacts lack a manifest sufficient to independently verify that provenance.
6. The README API table omits implemented CIF/XRDML endpoints and database-clear/import/capabilities/health routes.

## Required validation before manuscript claims

- Peak-position and FWHM error on known synthetic truth
- Sensitivity to angular step, noise, background, broadening, shift, preferred orientation, mixtures and overlap
- Parent-structure grouped classification evaluation
- Calibration assessment
- Retrieval top-k metrics
- Defined unknown-phase anomaly evaluation
- Independent experimental validation
- Failure-case reporting
