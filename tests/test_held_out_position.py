"""Tests of the held-out test that the tilt correction uses for detection."""

import dataclasses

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


def _tilt_and_one_loud_feature(seed: int = 0) -> CompoundProfiles:
    """Four layouts of noise with a row tilt in 20 features and one loud feature.

    The 20 features share a row tilt as large as their noise; a 21st feature is
    noise only, a thousand times larger, as a feature whose plate scale was
    divided by a tiny control MAD would be.
    """
    rng = np.random.default_rng(seed)
    n_layouts, n_features = 4, 20
    rows = np.tile(np.repeat(np.arange(N_ROWS), 4), n_layouts)
    columns = np.concatenate(
        [rng.permutation(np.tile(np.arange(2, 6), N_ROWS)) for _ in range(n_layouts)]
    )
    tilt = rng.normal(size=(N_ROWS, n_features))
    quiet = tilt[rows] + rng.normal(size=(len(rows), n_features))
    loud = 1000 * rng.normal(size=(len(rows), 1))
    return CompoundProfiles(
        np.hstack([quiet, loud]),
        rows,
        columns,
        np.repeat(np.arange(n_layouts), 4 * N_ROWS),
        np.array([f"K{i}" for i in range(len(rows))]),
    )


def test_one_loud_feature_cannot_hide_a_tilt() -> None:
    # Pooled in its own units, the loud feature would hold nearly all of the
    # statistic and drown the tilt; each feature counts equally, so the tilt the
    # other 20 share is found.
    evidence = held_out_map_test(_tilt_and_one_loud_feature(), N_ROWS, N_COLUMNS)
    assert found(evidence)


def test_left_out_compounds_do_not_shift_the_training_means() -> None:
    # Two layouts, one profile per row. Rows A to D hold compounds both layouts
    # share, at 10; rows E to H hold each layout's own compounds, at 0; there is
    # no position effect. Centered before the shared compounds were left out, the
    # kept training profiles sat at -5 and the map "predicted" the held-out rows
    # (a statistic of 0.71). Centered after, they carry nothing.
    rows = np.r_[np.arange(N_ROWS), np.arange(N_ROWS)]
    shared = rows < 4
    names = np.array(
        [f"S{r}" if r < 4 else f"{layout}{r}" for layout in "ab" for r in range(N_ROWS)]
    )
    profiles = CompoundProfiles(
        np.where(shared, 10.0, 0.0)[:, None] * np.ones((1, 3)),
        rows,
        np.full(2 * N_ROWS, 3),
        np.repeat([0, 1], N_ROWS),
        names,
    )
    evidence = held_out_map_test(profiles, N_ROWS, N_COLUMNS)
    assert not evidence.tested or abs(evidence.statistic) < 1e-9


def test_batches_of_one_compound_are_left_out_together_with_a_pattern() -> None:
    # The shared-compound design, with the second layout's compounds under a new
    # batch suffix. Matched by exact identifier, the batches stay in each other's
    # training profiles and predict each other (a statistic of about 0.5); with a
    # pattern that captures the compound without its batch, every compound is
    # left out of the other layout's training, and nothing is left to test.
    context, values = _shared_compounds_context()
    batch = np.where(context.plate_layout == 0, "-001", "-002")
    context = dataclasses.replace(
        context,
        compound=np.char.add(context.compound.astype(str), batch).astype(object),
    )
    assert TiltCorrection().detect(values, context).statistic > 0.4
    with_pattern = TiltCorrection(compound_pattern=r"^(K\d+)-")
    assert not with_pattern.detect(values, context).tested


def test_within_kind_permutation_handles_heteroscedastic_kinds() -> None:
    # Kind A sits in rows 0-3 with small variance; Kind B sits in rows 4-7 with
    # large variance, pure noise (no tilt). Shuffling within (layout, kind)
    # preserves kind-specific variance and keeps the null well-behaved.
    rng = np.random.default_rng(7)
    rows = np.tile(np.repeat(np.arange(8), 4), 2)
    cols = np.tile(np.tile(np.arange(4), 8), 2)
    layouts = np.repeat([0, 1], 32)
    kinds = np.where(rows < 4, "A", "B")
    scales = np.where(kinds == "A", 0.1, 5.0)[:, None]
    values = rng.normal(size=(len(rows), 10)) * scales
    profiles = CompoundProfiles(values, rows, cols, layouts, kinds=kinds)
    evidence = held_out_map_test(profiles, 8, 4, n_permutations=99, seed=0)
    assert evidence.tested
    assert evidence.p_value > 0.05


def test_degenerate_null_draws_are_zero_while_degenerate_observed_is_untested() -> None:
    # Observed statistic is finite (0.0), while the first seeded shuffled draw
    # produces constant held-out predictions (NaN -> 0.0) so the test stays tested.
    profiles = CompoundProfiles(
        np.array([[-1.0], [-1.0], [-1.0], [2.0], [2.0], [-1.0]]),
        np.array([1, 0, 1, 2, 0, 1]),
        np.array([0, 1, 1, 1, 2, 1]),
        np.array([0, 0, 0, 1, 1, 1]),
    )
    evidence = held_out_map_test(profiles, 3, 3, n_permutations=19, seed=0)
    assert evidence.tested
    assert np.isfinite(evidence.statistic)

    # Constant profiles in both layouts produce NaN observed -> untested.
    constant = CompoundProfiles(
        np.ones((6, 1)),
        np.array([0, 1, 2, 0, 1, 2]),
        np.array([0, 1, 2, 0, 1, 2]),
        np.array([0, 0, 0, 1, 1, 1]),
    )
    assert not held_out_map_test(constant, 3, 3, n_permutations=19, seed=0).tested
