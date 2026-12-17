# Benchmark

The unit and integration tests check that each piece works.
The benchmark sets the baseline: on simulated screens with known hits and known artifacts, how much of each artifact CytoDxRx removes, how well hits are still found, and how often it corrects something that is not there.
It follows Mpindi et al. (2015), [Impact of normalization methods on high-throughput screening data with high hit rates and drug testing with dose–response data](https://pubmed.ncbi.nlm.nih.gov/26254433/).

## The design of Mpindi et al.

Mpindi et al. simulated 384-well plates (306 drugs, 16 negative and 8 positive controls) with the controls either on the plate edge or scattered across it.
Inactive wells and hits were drawn from two normal distributions, with the hits all inhibiting, and the hit rate rose from 5% to 42%.
They compared the B-score (median polish) and a Loess fit by plate quality (Z′ factor and SSMD).
The B-score held up only below a 20% hit rate, because median polish takes a row or column full of hits for a position effect.
They recommend scattered controls.

This benchmark adopts the simulated plates with known hits, the sweep of hit rates up to 50%, hits that share a direction, scattered controls, and the B-score as the reference.
It differs in three ways: it plants known artifacts (Mpindi et al. planted none), it scores against the truth rather than by Z′ factor, and it has many features per well, as image-based profiles do.

## What is simulated

`cytodxrx.simulation` draws screens of eight 96-well plates: four plate layouts of 56 compounds, each on two replicate plates, with DMSO in columns 2 and 11 and in 8 wells among the compounds of each layout.
Each well has 30 features: noise with standard deviation 1, the compound's effect, and the planted artifacts; each plate then gets its own level and scale.
A compound is active with a chance equal to the hit rate, in one of two hit models:

- **random direction**: effects with mean 0 and standard deviation 1 per feature.
- **shared direction**: effects with mean 1 and standard deviation 0.5, like the inhibitors of Mpindi et al.

The sweep crosses both hit models, hit rates of 5, 10, 20, 35 and 50%, ten artifact settings (none, each of the four artifacts at two sizes, and all four together; sizes in units of the well noise) and ten seeds: 1,000 screens.
Each screen is drawn twice with the same seed, with and without its artifacts, so the noise and the hits are the same and the difference is the artifact alone.

## Methods and scores

Every method ends in robust z-scores per plate:

- **no correction**: each plate centered on the median of its control wells and divided by 1.4826 times their MAD.
- **CytoDxRx**: `run_corrections` with its defaults (the cell count is tested but not adjusted), then as no correction.
- **CytoDxRx, observed count**: as CytoDxRx, with the cell count adjusted by each well's own count.
- **B-score**: median polish of each plate's rows and columns, with the residuals divided by 1.4826 times their MAD.

The scores (`cytodxrx.benchmark`):

- **artifact left**: the variance of the output with the artifact minus the output without it, over the variance of the planted artifact. 0 removes it all.
  It can exceed 1: scaling on the controls spreads an artifact of the controls to every well, and an artifact that widens the spread also changes the scale.
- **hit-calling AUC**: how well the root mean square of a compound's mean z-scores ranks active compounds above inactive ones.
- **sensitivity and specificity** at a fixed threshold: a hit has a root mean square above 1.
- **found**: whether CytoDxRx's test found each artifact; when it was not planted, a false correction.

## Results

![Hit-calling AUC and specificity against hit rate](_static/benchmark.png)

The share of each artifact left, and how often CytoDxRx found each artifact, at a 50% hit rate with hits that share a direction (means of ten screens):

```{csv-table}
:file: _static/benchmark_table.csv
:header-rows: 1
```

What the benchmark shows:

- **No false corrections.** With nothing planted, no test found anything in 400 tests (100 screens, four tests each), up to a 50% hit rate. High hit rates do not make CytoDxRx correct biology.
- **The tilt is removed at any hit rate.** For a tilt as large as the noise, the share left falls from 0.61 to 0.23 and specificity rises from 0.3 to about 0.8; the hit rate barely matters, because the tilt is estimated from where each compound's replicates sit, not from medians of the plate.
- **The B-score fails at high hit rates, as Mpindi et al. found.** It removes every row and column artifact (they are its model), but with hits that share a direction its AUC falls from 0.99 at 5% to 0.79 at 50%, and its specificity at the fixed threshold is 0.6 to 0.8 even without artifacts, because median polish shrinks the spread of its residuals. With hits in random directions it holds up.
- **The cell count is only removed when asked.** By default it is tested and reported (found in 92 to 100% of screens), not adjusted; adjusting by the observed count lowers the share left at size 1 from 1.85 to 0.80.
- **A tilt is also found as a control-column offset**, because the tilt's column levels make the two control columns differ. That is the same technical effect seen from the controls.

Weaknesses it finds:

- **A control-column offset is found but mostly stays.** Control-column alignment maps each control column onto the plate's pooled controls, so half of a plate-specific offset of one column stays in all of that plate's controls; the control-to-interior offset works per layout and cannot remove it. Hit calling is not hurt here (AUC 0.98 to 1.0), but every compound on the plate is shifted after scaling on controls.
- **A control-to-interior offset is missed at size 1 and made worse at size 2.** At size 1 it was found in none of 100 screens. At size 2 it was found in 90%, but the share left rose from 0.73 to about 1.3 and specificity only rose from 0.04 to 0.27. The matching pools a layout's replicate plates in original units and onto only 16 interior controls; the simulated plates differ in level and scale, so it mixes plates.
- **Cell count is found in 2 to 4 of 100 screens with a planted tilt or control-to-interior offset**, where the simulated counts are pure noise. That is above the 1% significance level, though 4 of 100 can happen by chance (a chance of about 2%); a larger sweep would tell.

## Rerun

The fast tests in `tests/test_benchmark.py` check the baseline at a 50% hit rate on a few seeds.
The full sweep runs as a test of false corrections with

```bash
CYTODXRX_BENCHMARK=1 uv run pytest -m benchmark
```

and redraws this page's figure and table (about ten minutes) with

```bash
uv run python docs/make_benchmark.py
```
