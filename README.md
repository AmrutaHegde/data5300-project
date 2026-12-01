# DATA 5300: Redhawk Rides cancellation-fee experiment

Team project (Fall 2026). Should Redhawk Rides lower its \$5 rider cancellation fee to \$3 or \$1?
We analyze a rider-randomized experiment with three groups: \$5 (control), \$3 (treatment1), and \$1 (treatment2). It covers 530,756 riders and 1,402,312 ride requests from April 14 to May 26, 2019.

**Recommendation: keep the \$5 fee.** Lower fees raised cancellations (10.0% → 15.4% → 18.8%) and reduced completed rides per rider (2.34 → 2.25 → 2.16, so −7.9% at \$1; all pairwise differences have Bonferroni-adjusted p < 0.001).

## Files

| File | What it does |
|---|---|
| [`data_prep.ipynb`](./data_prep.ipynb) | **Part A**: load and join the data, quality checks, the team's data decisions, and the rider-level table |
| [`analysis.ipynb`](./analysis.ipynb) | **Parts B–F**: metrics, descriptive comparison, hypothesis tests, resampling and robustness checks, recommendation, follow-up design |
| [`redhawk.py`](./redhawk.py) | Shared code used by both notebooks (data loading, rider-level table, Welch / delta-method / Bonferroni / ANOVA / bootstrap / permutation / sample size) |
| `outputs/figures/`, `outputs/tables/` | Figures and tables produced by `analysis.ipynb` |

## How to reproduce

1. Install the dependencies (Python 3.10+):
   ```bash
   python3 -m pip install -r requirements.txt
   ```
2. Extract the course-provided `data5300data.zip` into a `data/` folder in this directory, so you have `data/ride_data.csv` and `data/experiment_data.csv`. The data are not in Git because of their size.
3. Run the steps in order from this directory:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace data_prep.ipynb
   jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
   ```
   You can also open the notebooks in Jupyter or VS Code and choose **Run All**. A full run takes under a minute.

All paths are relative, and random procedures use a fixed seed (`SEED = 5300` in `redhawk.py`).

## Methods in brief

- **Unit of analysis:** the rider, because riders were randomized. The cancellation rate uses rider-level (delta-method) standard errors.
- **Primary metric:** completed rides per rider. A ride counts as completed if it was not canceled and has both pickup and drop-off times (Definition B). Definition A, which only requires that the ride was not canceled, is a robustness check.
- **Tests:** α = 0.05, two-sided.
  - One-way ANOVA and Welch ANOVA, then pairwise Welch t-tests with Bonferroni adjustment (3 primary comparisons; 15 secondary comparisons in a separate family).
  - 95% confidence intervals for every difference.
- **Checks:**
  - sample ratio mismatch (chi-square)
  - rider bootstrap (10,000 resamples)
  - permutation test (9,999 resamples)
  - Definition A
  - capping and excluding heavy riders
  - weekly stability
