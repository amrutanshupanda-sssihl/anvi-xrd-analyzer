# ANVI Scientific Validation Framework

This directory is intentionally separate from the production application. It preserves the audited ANVI baseline and contains reproducible validation code, tests, manifests, and reports.

## Audited baseline

- Repository: `amrutanshupanda-sssihl/anvi-xrd-analyzer`
- Baseline commit: `853e75728cfd7e4ffa476e34a604dd74c41a90b0`
- Audit branch: `validation/scientific-audit`
- Baseline application files are not modified by this validation layer.

## Principles

1. Original-version results and improved-version results are reported separately.
2. No benchmark result may be fabricated or inferred from documentation alone.
3. Synthetic validation and independent experimental validation are distinct.
4. Patterns derived from the same parent structure must remain in the same data split.
5. Classifier probabilities are not called calibrated confidence unless calibration is demonstrated.
6. All failures and exceptions are retained in machine-readable logs.

## Stage 1 deliverables

- `audit/repository_audit.md`
- `audit/capability_matrix.csv`
- `audit/endpoint_inventory.csv`
- `audit/scientific_risk_register.csv`
- `tests/` for regression and scientific behavior tests


## Stage 2 — Materials Project structure dataset

The Stage-2 builder is implemented in:

`validation/datasets/materials_project.py`

Default design: 350 structures, 50 from each crystal system. It uses the
official `mp-api` summary endpoint, writes CIF SHA-256 hashes and provenance,
screens near-duplicates with pymatgen `StructureMatcher`, and records all
duplicate exclusions.

Run locally after setting the API key in the environment:

```bash
export MP_API_KEY="..."
pip install -r validation/requirements-validation.txt
python -m validation.datasets.materials_project
```

Generated bulk data and API caches are intentionally ignored by Git. The
manifest schema and selection configuration remain version controlled.
