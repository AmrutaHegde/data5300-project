"""Shared helpers for the Redhawk Rides cancellation-fee project (DATA 5300, Fall 2026).

Both notebooks import this module so that the data, the rider-level table, and the
statistical methods are defined in exactly one place.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SEED = 5300
ALPHA = 0.05
B_RESAMPLES = 10_000  # bootstrap resamples (MSSR 5.9 / Lecture 9: B >= 10,000)
VARIANTS = ["control", "treatment1", "treatment2"]
FEES = {"control": 5, "treatment1": 3, "treatment2": 1}
LABELS = {"control": "$5 (control)", "treatment1": "$3", "treatment2": "$1"}
SHORT = {"control": "$5", "treatment1": "$3", "treatment2": "$1"}
COLORS = {"control": "#22577A", "treatment1": "#D38B27", "treatment2": "#B54A62"}
# Treatment minus reference; the first two compare each lower fee with the $5 control.
PAIRS = [("treatment1", "control"), ("treatment2", "control"), ("treatment2", "treatment1")]
TZ_SUFFIX = " America/Los_Angeles"

RIDER_COLUMNS = [
    "rider_id", "variant", "cancel_penalty", "total_requests", "canceled_requests",
    "completed_requests", "total_rider_payments", "cancellation_rate", "repeat_request",
    "completed_requests_def_a",
]


def pair_label(treatment: str, reference: str) -> str:
    return f"{SHORT[treatment]} vs {SHORT[reference]}"


# ----------------------------------------------------------------------------- data

def load_data(data_dir="data"):
    """Load both CSV files and join them on rider_id (one assignment per rider)."""
    data_dir = Path(data_dir)
    rides = pd.read_csv(data_dir / "ride_data.csv")
    assign = pd.read_csv(data_dir / "experiment_data.csv")
    df = rides.merge(assign, on="rider_id", how="left", validate="many_to_one")
    assert len(df) == len(rides) and df.variant.notna().all(), "Every ride needs an assignment"
    return add_completion_flags(df), assign


def add_completion_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add the two agreed definitions of a completed ride."""
    # Definition B (primary): not canceled AND both pickup and drop-off were recorded.
    df["completed_b"] = ((df.cancellation_flag == 0)
                         & df.picked_up_at_local.notna()
                         & df.dropped_off_at_local.notna()).astype(int)
    # Definition A (robustness check): not canceled.
    df["completed_a"] = (df.cancellation_flag == 0).astype(int)
    return df


def parse_local_time(series: pd.Series) -> pd.Series:
    return (pd.to_datetime(series.str.replace(TZ_SUFFIX, "", regex=False),
                           format="%Y-%m-%d %H:%M:%S.%f")
            .dt.tz_localize("America/Los_Angeles"))


def build_rider_level(df: pd.DataFrame, assign: pd.DataFrame) -> pd.DataFrame:
    """One row per randomized rider (the unit of randomization and of analysis)."""
    per_rider = df.groupby("rider_id").agg(
        total_requests=("ride_id", "size"),
        canceled_requests=("cancellation_flag", "sum"),
        completed_requests=("completed_b", "sum"),
        completed_requests_def_a=("completed_a", "sum"),
        total_rider_payments=("rider_paid_amount", "sum"),
    ).reset_index()
    riders = assign.merge(per_rider, on="rider_id", how="left", validate="one_to_one")
    counts = ["total_requests", "canceled_requests", "completed_requests", "completed_requests_def_a"]
    # Riders who were randomized but never requested a ride keep zeros (none exist in this export).
    riders[counts] = riders[counts].fillna(0).astype(int)
    riders["total_rider_payments"] = riders.total_rider_payments.fillna(0.0)
    riders["cancellation_rate"] = (riders.canceled_requests
                                   / riders.total_requests.where(riders.total_requests > 0))
    riders["repeat_request"] = (riders.total_requests >= 2).astype(int)
    return riders[RIDER_COLUMNS]


# ------------------------------------------------------------------------ statistics

def welch_test(treatment, reference, alpha=ALPHA) -> dict:
    """Welch two-sample t-test and CI for mean(treatment) - mean(reference)."""
    x = np.asarray(treatment, dtype=float)
    y = np.asarray(reference, dtype=float)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    diff = x.mean() - y.mean()
    t = diff / se
    q = stats.t.ppf(1 - alpha / 2, df)
    return {
        "treatment_mean": x.mean(), "reference_mean": y.mean(), "difference": diff,
        "relative_pct": 100 * diff / y.mean(), "se": se, "statistic": t, "df": df,
        "ci_low": diff - q * se, "ci_high": diff + q * se,
        "p_value": 2 * stats.t.sf(abs(t), df),
    }


def ratio_with_se(numerator, denominator):
    """Ratio of totals sum(C)/sum(R) with its rider-level delta-method SE (Lecture 7, p. 58)."""
    c = np.asarray(numerator, dtype=float)
    r = np.asarray(denominator, dtype=float)
    ratio = c.sum() / r.sum()
    residual = c - ratio * r
    se = residual.std(ddof=1) / (r.mean() * np.sqrt(len(r)))
    return ratio, se


def ratio_diff_test(c_trt, r_trt, c_ref, r_ref, alpha=ALPHA) -> dict:
    """Two-sample z-test and CI for a difference in request-weighted rates (riders independent)."""
    p1, se1 = ratio_with_se(c_trt, r_trt)
    p0, se0 = ratio_with_se(c_ref, r_ref)
    se = np.sqrt(se1 ** 2 + se0 ** 2)
    diff = p1 - p0
    z = diff / se
    q = stats.norm.ppf(1 - alpha / 2)
    return {
        "treatment_mean": p1, "reference_mean": p0, "difference": diff,
        "relative_pct": 100 * diff / p0, "se": se, "statistic": z, "df": np.nan,
        "ci_low": diff - q * se, "ci_high": diff + q * se,
        "p_value": 2 * stats.norm.sf(abs(z)),
    }


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (FWER control, never less powerful than Bonferroni)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    out = np.empty_like(p)
    out[order] = adjusted
    return out


def one_way_anova(groups) -> dict:
    """Classical one-way ANOVA F-test plus eta-squared (MSSR Ch. 12, Lecture 8)."""
    groups = [np.asarray(g, dtype=float) for g in groups]
    f, p = stats.f_oneway(*groups)
    pooled = np.concatenate(groups)
    sst = ((pooled - pooled.mean()) ** 2).sum()
    sstr = sum(len(g) * (g.mean() - pooled.mean()) ** 2 for g in groups)
    return {"F": f, "df1": len(groups) - 1, "df2": len(pooled) - len(groups),
            "p_value": p, "eta_squared": sstr / sst}


def welch_anova(groups) -> dict:
    """Welch's one-way ANOVA, which does not assume equal variances (R: oneway.test)."""
    groups = [np.asarray(g, dtype=float) for g in groups]
    k = len(groups)
    n = np.array([len(g) for g in groups])
    m = np.array([g.mean() for g in groups])
    w = n / np.array([g.var(ddof=1) for g in groups])
    mw = (w * m).sum() / w.sum()
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    f = a / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam)
    df2 = (k ** 2 - 1) / (3 * lam)
    return {"F": f, "df1": k - 1, "df2": df2, "p_value": stats.f.sf(f, k - 1, df2)}


def _value_counts(x):
    values, counts = np.unique(np.asarray(x), return_counts=True)
    return values.astype(float), counts


def bootstrap_mean_diff(treatment, reference, rng, b=B_RESAMPLES, alpha=ALPHA) -> dict:
    """Two-sample bootstrap percentile CI for a difference in means (MSSR 5.4).

    Resampling riders with replacement is equivalent to drawing multinomial counts over the
    distinct rider values, which keeps 10,000 resamples of ~177,000 riders fast.
    """
    def boot_means(x):
        values, counts = _value_counts(x)
        draws = rng.multinomial(len(x), counts / counts.sum(), size=b)
        return draws @ values / len(x)

    diffs = boot_means(treatment) - boot_means(reference)
    low, high = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"boot_se": diffs.std(ddof=1), "ci_low": low, "ci_high": high}


def bootstrap_ratio_diff(c_trt, r_trt, c_ref, r_ref, rng, b=B_RESAMPLES, alpha=ALPHA) -> dict:
    """Rider-cluster bootstrap for a difference in request-weighted rates (Lecture 9, p. 60)."""
    def boot_rates(c, r):
        pairs = pd.DataFrame({"c": c, "r": r}).value_counts().reset_index(name="n")
        draws = rng.multinomial(len(c), pairs.n / pairs.n.sum(), size=b)
        return (draws @ pairs.c.to_numpy()) / (draws @ pairs.r.to_numpy())

    diffs = boot_rates(c_trt, r_trt) - boot_rates(c_ref, r_ref)
    low, high = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"boot_se": diffs.std(ddof=1), "ci_low": low, "ci_high": high}


def permutation_mean_diff(treatment, reference, rng, b=9_999) -> dict:
    """Two-sided permutation test of equal means (MSSR Ch. 3).

    Randomly relabeling riders is the same as drawing the treatment group's values from the
    pooled values without replacement, i.e., a multivariate hypergeometric draw.
    """
    x = np.asarray(treatment)
    y = np.asarray(reference)
    values, counts = _value_counts(np.concatenate([x, y]))
    total = values @ counts
    draws = rng.multivariate_hypergeometric(counts, len(x), size=b)
    sum_x = draws @ values
    perm_diffs = sum_x / len(x) - (total - sum_x) / len(y)
    observed = x.mean() - y.mean()
    extreme = np.sum(np.abs(perm_diffs) >= abs(observed) - 1e-12)
    return {"observed": observed, "p_value": (extreme + 1) / (b + 1), "resamples": b}


def sample_size_per_arm(sd: float, delta: float, alpha=ALPHA, power=0.80) -> int:
    """Two-sample size per arm: n = 2 (z_{1-a/2} + z_{power})^2 sd^2 / delta^2 (Lecture 4)."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(2 * z ** 2 * sd ** 2 / delta ** 2))


def p_text(p: float) -> str:
    if p < 1e-300:
        return "< 1e-300"
    if p < 0.001:
        return f"{p:.1e}"
    return f"{p:.3f}"


# --------------------------------------------------------------------------- plots

def plot_style():
    plt.rcParams.update({
        "text.parse_math": False,  # keep "$" literal in labels
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
