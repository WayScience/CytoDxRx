"""Tests of the held-out test that the tilt correction uses for detection."""

import numpy as np

from cytodxrx.correction import CorrectionContext
from cytodxrx.correction_pipeline import found
from cytodxrx.corrections.tilt import TiltCorrection
from cytodxrx.held_out_position import held_out_map_test
from cytodxrx.position_map import CompoundProfiles, compound_profiles

N_ROWS, N_COLUMNS = 8, 12


def _two_layouts_of_noise(seed: int) -> CompoundProfiles:
    """Two layouts, one compound per row each, in shuffled columns; noise only."""
    rng = np.random.default_rng(seed)
    rows = np.r_[np.arange(N_ROWS), np.arange(N_ROWS)]
    columns = np.r_[rng.permutation(N_ROWS), rng.permutation(N_ROWS)] + 2
    return CompoundProfiles(
        rng.normal(size=(2 * N_ROWS, 5)),
        rows,
        columns,
        np.repeat([0, 1], N_ROWS),
        np.array([f"{layout}{row}" for layout in "ab" for row in range(N_ROWS)]),
    )


def test_false_findings_stay_near_the_level_with_two_layouts() -> None:
    # With two layouts each predicts the other, so the two folds are not
    # independent. Shuffling each fold on its own made the null too narrow: about
    # 11% of noise-only cases fell below 0.05. Shuffling the positions of both
    # layouts together keeps the dependence. 200 cases at 0.05 expect 10
    # findings; 19 or more happen with a probability below 0.01.
    findings = 0
    for seed in range(200):
        evidence = held_out_map_test(
            _two_layouts_of_noise(seed), N_ROWS, N_COLUMNS, n_permutations=99
        )
        findings += evidence.tested and evidence.p_value < 0.05
    assert findings <= 18


def _shared_compounds_context() -> tuple[CorrectionContext, np.ndarray]:
    """Two layouts, each on two plates, with the same compounds in the same rows.

    Each row holds two compounds, in columns 3 and 4 in one layout and swapped in
    the other. Every compound has a strong effect of its own and there is no
    position effect: the row means follow the compounds, which is biology.
    """
    rng = np.random.default_rng(0)
    effect = {
        f"K{row}{k}": rng.normal(scale=5.0, size=3)
        for row in range(8)
        for k in range(2)
    }
    plate, well, row, column, compound, layout, values = [], [], [], [], [], [], []
    for layout_number in range(2):
        for plate_number in range(2):
            for r in range(8):
                for k in range(2):
                    c = 3 + (k if layout_number == 0 else 1 - k)
                    name = f"K{r}{k}"
                    plate.append(f"P{layout_number}{plate_number}")
                    well.append(f"{chr(ord('A') + r)}{c:02d}")
                    row.append(r)
                    column.append(c)
                    compound.append(name)
                    layout.append(layout_number)
                    values.append(effect[name] + rng.normal(scale=0.1, size=3))
    n = len(plate)
    context = CorrectionContext(
        features=("f", "g", "h"),
        plate=np.array(plate),
        well=np.array(well),
        role=np.array(["compound"] * n),
        row=np.array(row),
        column=np.array(column),
        compound=np.array(compound, dtype=object),
        plate_layout=np.array(layout),
        cell_count=np.full(n, np.nan),
        n_rows=N_ROWS,
        n_columns=N_COLUMNS,
    )
    return context, np.array(values)


def test_shared_compounds_do_not_pass_for_a_tilt() -> None:
    # Held out, a layout's compounds sit in the training layout too, in the same
    # rows; their effects would predict the held-out rows perfectly. Training
    # profiles of the held-out layout's compounds are left out, so nothing is left
    # to predict with and the tilt is not found.
    context, values = _shared_compounds_context()
    evidence = TiltCorrection().detect(values, context)
    assert not found(evidence)


def test_detection_profiles_never_mix_layouts() -> None:
    # Compound K00 sits in well A03 in both layouts. Detection forms one profile
    # per layout and well, so K00 gives two profiles, one per layout, and a
    # held-out layout's wells never reach its training profiles.
    context, values = _shared_compounds_context()
    profiles = compound_profiles(
        values, context, np.arange(context.n_wells), "layout_well"
    )
    k00 = profiles.compounds == "K00"
    assert sorted(profiles.layouts[k00].tolist()) == [0, 1]
    assert len(profiles.values) == 2 * 16
