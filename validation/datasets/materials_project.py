"""Phase 2: reproducible Materials Project structure dataset builder.

The builder uses the official mp-api summary endpoint, writes CIF files and a
machine-readable manifest, caches raw query records, and removes structural
near-duplicates using pymatgen StructureMatcher.

Credentials are read ONLY from the MP_API_KEY environment variable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

CRYSTAL_SYSTEMS = (
    "Cubic",
    "Tetragonal",
    "Orthorhombic",
    "Hexagonal",
    "Trigonal",
    "Monoclinic",
    "Triclinic",
)

PRIORITY_FAMILIES = (
    "metal",
    "oxide",
    "perovskite",
    "spinel",
    "battery",
    "mineral",
    "layered",
)

# Formula anchors are candidate generators, not scientific labels by themselves.
# Final family tags are computed from retrieved composition/structure metadata.
FAMILY_FORMULA_ANCHORS: dict[str, tuple[str, ...]] = {
    "metal": ("Fe", "Cu", "Al", "Ni", "Co", "Ti", "W", "Mo", "Ag", "Au"),
    "oxide": ("SiO2", "Al2O3", "TiO2", "Fe2O3", "ZnO", "CeO2", "ZrO2"),
    "perovskite": ("BaTiO3", "SrTiO3", "CaTiO3", "BiFeO3", "KNbO3"),
    "spinel": ("MgAl2O4", "Fe3O4", "LiMn2O4", "Co3O4", "ZnFe2O4"),
    "battery": ("LiFePO4", "LiCoO2", "LiNiO2", "LiMn2O4", "NaCoO2", "TiS2"),
    "mineral": ("SiO2", "CaCO3", "FeS2", "CaF2", "Mg2SiO4", "ZrSiO4"),
    "layered": ("MoS2", "WS2", "BN", "TiS2", "NbSe2", "TaS2", "C"),
}

TRANSITION_OR_BATTERY_ELEMENTS = {
    "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Mo", "W", "Nb",
}


@dataclass(frozen=True)
class DatasetConfig:
    target_total: int = 350
    target_per_system: int = 50
    candidate_pool_per_system: int = 500
    max_energy_above_hull_ev_atom: float = 0.10
    max_sites: int = 200
    random_seed: int = 20261212
    include_gnome: bool = False
    matcher_ltol: float = 0.20
    matcher_stol: float = 0.30
    matcher_angle_tol: float = 5.0


@dataclass
class SelectedRecord:
    mp_id: str
    formula_pretty: str
    formula_reduced: str
    formula_anonymous: str
    crystal_system: str
    space_group_symbol: str
    space_group_number: int | None
    energy_above_hull_ev_atom: float | None
    is_stable: bool | None
    is_metal: bool | None
    nsites: int
    density_g_cm3: float | None
    volume_a3: float | None
    dimensionality: int | None
    family_tags: str
    selection_families: str
    database_ids: str
    retrieval_timestamp_utc: str
    mp_database_version: str
    cif_path: str
    cif_sha256: str


def _doc_value(doc: Any, name: str, default: Any = None) -> Any:
    if isinstance(doc, dict):
        return doc.get(name, default)
    return getattr(doc, name, default)


def _symmetry_value(symmetry: Any, name: str, default: Any = None) -> Any:
    if symmetry is None:
        return default
    if isinstance(symmetry, dict):
        return symmetry.get(name, default)
    return getattr(symmetry, name, default)


def _system_name(doc: Any) -> str:
    sym = _doc_value(doc, "symmetry")
    raw = _symmetry_value(sym, "crystal_system", "")
    if hasattr(raw, "value"):
        raw = raw.value
    text = str(raw)
    for system in CRYSTAL_SYSTEMS:
        if text.lower() == system.lower():
            return system
    return text


def _safe_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _db_ids_json(value: Any) -> str:
    if value is None:
        return "{}"
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except TypeError:
        return json.dumps({"raw": str(value)}, sort_keys=True)


def infer_family_tags(
    *,
    elements: Iterable[str],
    formula_anonymous: str,
    is_metal: bool | None,
    dimensionality: int | None,
) -> set[str]:
    """Assign transparent, reproducible family tags.

    Perovskite/spinel tags are stoichiometric candidates rather than a claim of
    a specific prototype. The manifest makes this explicit.
    """
    els = set(elements)
    tags: set[str] = set()
    anon = (formula_anonymous or "").replace(" ", "")

    if len(els) == 1 and is_metal is True:
        tags.add("metal")
    if "O" in els and len(els) >= 2:
        tags.add("oxide")
    if "O" in els and anon in {"ABC3", "AB3C"}:
        tags.add("perovskite")
    if "O" in els and anon in {"AB2C4", "A2BC4"}:
        tags.add("spinel")
    if ({"Li", "Na"} & els) and (TRANSITION_OR_BATTERY_ELEMENTS & els):
        tags.add("battery")
    if dimensionality == 2:
        tags.add("layered")
    return tags


def _structure_dimensionality(structure: Any) -> int | None:
    try:
        from pymatgen.analysis.dimensionality import get_dimensionality_larsen
        from pymatgen.analysis.local_env import CrystalNN

        graph = CrystalNN().get_bonded_structure(structure)
        return int(get_dimensionality_larsen(graph))
    except Exception:
        return None


def _structure_elements(structure: Any) -> list[str]:
    return sorted({str(el) for el in structure.composition.elements})


def _cache_record(doc: Any, selection_families: set[str]) -> dict[str, Any]:
    structure = _doc_value(doc, "structure")
    symmetry = _doc_value(doc, "symmetry")
    return {
        "material_id": str(_doc_value(doc, "material_id")),
        "formula_pretty": str(_doc_value(doc, "formula_pretty", "")),
        "formula_anonymous": str(_doc_value(doc, "formula_anonymous", "")),
        "energy_above_hull": _safe_float(_doc_value(doc, "energy_above_hull")),
        "is_stable": _doc_value(doc, "is_stable"),
        "is_metal": _doc_value(doc, "is_metal"),
        "nsites": _safe_int(_doc_value(doc, "nsites")),
        "density": _safe_float(_doc_value(doc, "density")),
        "volume": _safe_float(_doc_value(doc, "volume")),
        "database_IDs": _doc_value(doc, "database_IDs", {}),
        "symmetry": {
            "crystal_system": str(_symmetry_value(symmetry, "crystal_system", "")),
            "symbol": str(_symmetry_value(symmetry, "symbol", "")),
            "number": _safe_int(_symmetry_value(symmetry, "number")),
        },
        "structure": structure.as_dict(),
        "selection_families": sorted(selection_families),
    }


def _query_fields() -> list[str]:
    return [
        "material_id",
        "formula_pretty",
        "formula_anonymous",
        "structure",
        "symmetry",
        "energy_above_hull",
        "is_stable",
        "is_metal",
        "nsites",
        "density",
        "volume",
        "database_IDs",
    ]


def fetch_candidate_pool(mpr: Any, config: DatasetConfig) -> tuple[list[Any], dict[str, set[str]]]:
    """Retrieve targeted anchors plus a broad, bounded pool per crystal system."""
    docs_by_id: dict[str, Any] = {}
    selection_families: dict[str, set[str]] = defaultdict(set)
    fields = _query_fields()

    for family, formulas in FAMILY_FORMULA_ANCHORS.items():
        docs = mpr.materials.summary.search(
            formula=list(formulas),
            deprecated=False,
            energy_above_hull=(0, config.max_energy_above_hull_ev_atom),
            num_sites=(1, config.max_sites),
            include_gnome=config.include_gnome,
            fields=fields,
            chunk_size=250,
        )
        for doc in docs:
            mpid = str(_doc_value(doc, "material_id"))
            docs_by_id[mpid] = doc
            selection_families[mpid].add(family)

    for system in CRYSTAL_SYSTEMS:
        docs = mpr.materials.summary.search(
            crystal_system=system,
            deprecated=False,
            energy_above_hull=(0, config.max_energy_above_hull_ev_atom),
            num_sites=(1, config.max_sites),
            include_gnome=config.include_gnome,
            fields=fields,
            num_chunks=1,
            chunk_size=config.candidate_pool_per_system,
            _sort_fields="energy_above_hull",
        )
        for doc in docs:
            docs_by_id[str(_doc_value(doc, "material_id"))] = doc

    return list(docs_by_id.values()), selection_families


def write_query_cache(
    path: Path,
    docs: Iterable[Any],
    selection_families: dict[str, set[str]],
    *,
    mp_database_version: str,
    retrieved_at: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "retrieved_at_utc": retrieved_at,
        "mp_database_version": mp_database_version,
        "records": [
            _cache_record(doc, selection_families.get(str(_doc_value(doc, "material_id")), set()))
            for doc in docs
        ],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _candidate_sort_key(
    doc: Any,
    selection_families: set[str],
    already_covered: set[str],
    seeded_tiebreak: dict[str, float],
) -> tuple:
    mpid = str(_doc_value(doc, "material_id"))
    new_priority = len((selection_families & set(PRIORITY_FAMILIES)) - already_covered)
    stable = bool(_doc_value(doc, "is_stable", False))
    ehull = _safe_float(_doc_value(doc, "energy_above_hull"))
    nsites = _safe_int(_doc_value(doc, "nsites")) or 10**9
    return (
        -new_priority,
        -int(bool(selection_families)),
        -int(stable),
        ehull if ehull is not None else float("inf"),
        nsites,
        seeded_tiebreak[mpid],
        mpid,
    )


def _is_near_duplicate(structure: Any, accepted_by_formula: dict[str, list[Any]], matcher: Any) -> tuple[bool, str | None]:
    formula = structure.composition.reduced_formula
    for prior in accepted_by_formula.get(formula, []):
        try:
            if matcher.fit(prior["structure"], structure):
                return True, prior["mp_id"]
        except Exception:
            continue
    return False, None


def select_and_export(
    docs: list[Any],
    selection_families: dict[str, set[str]],
    *,
    config: DatasetConfig,
    output_dir: Path,
    mp_database_version: str,
    retrieved_at: str,
) -> tuple[list[SelectedRecord], list[dict[str, str]]]:
    from pymatgen.analysis.structure_matcher import StructureMatcher

    cif_dir = output_dir / "cif"
    cif_dir.mkdir(parents=True, exist_ok=True)
    matcher = StructureMatcher(
        ltol=config.matcher_ltol,
        stol=config.matcher_stol,
        angle_tol=config.matcher_angle_tol,
        primitive_cell=True,
        scale=True,
        attempt_supercell=False,
    )

    rng = random.Random(config.random_seed)
    seeded_tiebreak = {
        str(_doc_value(doc, "material_id")): rng.random()
        for doc in sorted(docs, key=lambda d: str(_doc_value(d, "material_id")))
    }

    by_system: dict[str, list[Any]] = defaultdict(list)
    for doc in docs:
        system = _system_name(doc)
        if system in CRYSTAL_SYSTEMS and _doc_value(doc, "structure") is not None:
            by_system[system].append(doc)

    selected: list[SelectedRecord] = []
    duplicates: list[dict[str, str]] = []
    accepted_by_formula: dict[str, list[dict[str, Any]]] = defaultdict(list)
    covered_families: set[str] = set()

    for system in CRYSTAL_SYSTEMS:
        pool = list(by_system.get(system, []))
        accepted_for_system = 0

        while pool and accepted_for_system < config.target_per_system:
            pool.sort(
                key=lambda d: _candidate_sort_key(
                    d,
                    selection_families.get(str(_doc_value(d, "material_id")), set()),
                    covered_families,
                    seeded_tiebreak,
                )
            )
            doc = pool.pop(0)
            mpid = str(_doc_value(doc, "material_id"))
            structure = _doc_value(doc, "structure")
            reduced = structure.composition.reduced_formula

            is_dup, prior_mpid = _is_near_duplicate(structure, accepted_by_formula, matcher)
            if is_dup:
                duplicates.append(
                    {
                        "excluded_mp_id": mpid,
                        "kept_mp_id": prior_mpid or "",
                        "formula_reduced": reduced,
                        "crystal_system": system,
                        "reason": "StructureMatcher near-duplicate",
                    }
                )
                continue

            dimensionality = _structure_dimensionality(structure)
            inferred = infer_family_tags(
                elements=_structure_elements(structure),
                formula_anonymous=str(_doc_value(doc, "formula_anonymous", "")),
                is_metal=_doc_value(doc, "is_metal"),
                dimensionality=dimensionality,
            )
            requested = selection_families.get(mpid, set())
            # Mineral is an anchor-selection category only; it is not inferred
            # from composition because "mineral" is provenance/occurrence based.
            family_tags = set(inferred)
            if "mineral" in requested:
                family_tags.add("mineral_candidate")

            cif_path = cif_dir / f"{mpid}.cif"
            structure.to(filename=str(cif_path), fmt="cif")
            cif_hash = hashlib.sha256(cif_path.read_bytes()).hexdigest()

            symmetry = _doc_value(doc, "symmetry")
            record = SelectedRecord(
                mp_id=mpid,
                formula_pretty=str(_doc_value(doc, "formula_pretty", "")),
                formula_reduced=reduced,
                formula_anonymous=str(_doc_value(doc, "formula_anonymous", "")),
                crystal_system=system,
                space_group_symbol=str(_symmetry_value(symmetry, "symbol", "")),
                space_group_number=_safe_int(_symmetry_value(symmetry, "number")),
                energy_above_hull_ev_atom=_safe_float(_doc_value(doc, "energy_above_hull")),
                is_stable=_doc_value(doc, "is_stable"),
                is_metal=_doc_value(doc, "is_metal"),
                nsites=len(structure),
                density_g_cm3=_safe_float(_doc_value(doc, "density")),
                volume_a3=_safe_float(_doc_value(doc, "volume")),
                dimensionality=dimensionality,
                family_tags=";".join(sorted(family_tags)),
                selection_families=";".join(sorted(requested)),
                database_ids=_db_ids_json(_doc_value(doc, "database_IDs", {})),
                retrieval_timestamp_utc=retrieved_at,
                mp_database_version=mp_database_version,
                cif_path=str(cif_path.relative_to(output_dir.parent.parent)).replace("\\", "/"),
                cif_sha256=cif_hash,
            )
            selected.append(record)
            accepted_by_formula[reduced].append({"mp_id": mpid, "structure": structure})
            covered_families.update(requested)
            covered_families.update(family_tags)
            accepted_for_system += 1

    if len(selected) > config.target_total:
        selected = selected[: config.target_total]

    return selected, duplicates


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    output_dir: Path,
    selected: list[SelectedRecord],
    duplicates: list[dict[str, str]],
    *,
    config: DatasetConfig,
    mp_database_version: str,
    retrieved_at: str,
) -> None:
    rows = [asdict(r) for r in selected]
    write_csv(output_dir / "manifest.csv", rows)
    write_csv(output_dir / "duplicates.csv", duplicates)

    system_counts: dict[str, int] = defaultdict(int)
    family_counts: dict[str, int] = defaultdict(int)
    for rec in selected:
        system_counts[rec.crystal_system] += 1
        for tag in filter(None, rec.family_tags.split(";")):
            family_counts[tag] += 1

    summary = {
        "retrieved_at_utc": retrieved_at,
        "mp_database_version": mp_database_version,
        "selected_count": len(selected),
        "duplicate_exclusions": len(duplicates),
        "crystal_system_counts": dict(sorted(system_counts.items())),
        "family_tag_counts": dict(sorted(family_counts.items())),
        "config": asdict(config),
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def build_dataset(output_dir: Path, config: DatasetConfig) -> None:
    api_key = os.environ.get("MP_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "MP_API_KEY is not set. Obtain a Materials Project API key and expose it "
            "as an environment variable; never commit it to the repository."
        )

    from mp_api.client import MPRester

    retrieved_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    with MPRester(api_key) as mpr:
        mp_database_version = str(
            getattr(mpr, "current_db_version", None)
            or getattr(mpr, "db_version", None)
            or "unknown"
        )

        docs, selection_families = fetch_candidate_pool(mpr, config)

    cache_name = retrieved_at[:10].replace("-", "") + "_summary_candidates.json"
    write_query_cache(
        output_dir / "cache" / cache_name,
        docs,
        selection_families,
        mp_database_version=mp_database_version,
        retrieved_at=retrieved_at,
    )

    selected, duplicates = select_and_export(
        docs,
        selection_families,
        config=config,
        output_dir=output_dir,
        mp_database_version=mp_database_version,
        retrieved_at=retrieved_at,
    )
    write_outputs(
        output_dir,
        selected,
        duplicates,
        config=config,
        mp_database_version=mp_database_version,
        retrieved_at=retrieved_at,
    )

    missing = {
        system: config.target_per_system
        - sum(r.crystal_system == system for r in selected)
        for system in CRYSTAL_SYSTEMS
    }
    missing = {k: v for k, v in missing.items() if v > 0}
    if missing:
        raise RuntimeError(
            "Dataset built but crystal-system quotas were not met after duplicate "
            f"removal: {missing}. Increase candidate_pool_per_system and rerun."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ANVI Phase-2 Materials Project dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("validation/data/materials_project"),
        help="Output directory (default: validation/data/materials_project)",
    )
    parser.add_argument("--target-per-system", type=int, default=50)
    parser.add_argument("--candidate-pool-per-system", type=int, default=500)
    parser.add_argument("--max-ehull", type=float, default=0.10)
    parser.add_argument("--max-sites", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261212)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DatasetConfig(
        target_total=7 * args.target_per_system,
        target_per_system=args.target_per_system,
        candidate_pool_per_system=args.candidate_pool_per_system,
        max_energy_above_hull_ev_atom=args.max_ehull,
        max_sites=args.max_sites,
        random_seed=args.seed,
    )
    build_dataset(args.output, cfg)


if __name__ == "__main__":
    main()
