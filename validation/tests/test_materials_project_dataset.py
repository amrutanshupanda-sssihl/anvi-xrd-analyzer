from validation.datasets.materials_project import (
    CRYSTAL_SYSTEMS,
    DatasetConfig,
    infer_family_tags,
)


def test_default_design_targets_350_balanced_structures():
    cfg = DatasetConfig()
    assert len(CRYSTAL_SYSTEMS) == 7
    assert cfg.target_per_system == 50
    assert cfg.target_total == 350
    assert cfg.target_per_system * len(CRYSTAL_SYSTEMS) == cfg.target_total


def test_family_tags_elemental_metal():
    tags = infer_family_tags(
        elements=["Fe"],
        formula_anonymous="A",
        is_metal=True,
        dimensionality=3,
    )
    assert "metal" in tags


def test_family_tags_oxide_perovskite_candidate():
    tags = infer_family_tags(
        elements=["Ba", "Ti", "O"],
        formula_anonymous="ABC3",
        is_metal=False,
        dimensionality=3,
    )
    assert "oxide" in tags
    assert "perovskite" in tags


def test_family_tags_spinel_candidate():
    tags = infer_family_tags(
        elements=["Mg", "Al", "O"],
        formula_anonymous="AB2C4",
        is_metal=False,
        dimensionality=3,
    )
    assert "oxide" in tags
    assert "spinel" in tags


def test_family_tags_battery_and_layered():
    tags = infer_family_tags(
        elements=["Li", "Co", "O"],
        formula_anonymous="ABC2",
        is_metal=False,
        dimensionality=2,
    )
    assert "battery" in tags
    assert "layered" in tags
