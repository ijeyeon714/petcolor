"""Composition ranking and PCA monotonicity, without automatic final selection."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Monotonicity:
    """Reverse-variation fraction and PCA direction diagnostics."""

    reverse_fraction: float
    pca_variance_fraction: float
    status: str


def monotonicity(points: np.ndarray, conf: dict[str, Any]) -> Monotonicity:
    """Orient PCA by endpoint displacement; flag unstable or constant directions."""
    if len(points) < 2:
        return Monotonicity(np.nan, np.nan, "INSUFFICIENT_PH")
    centered = points-points.mean(axis=0)
    _, singular, directions = np.linalg.svd(centered, full_matrices=False)
    variance = singular**2
    total = variance.sum()
    if total <= conf["zero_tolerance"]:
        return Monotonicity(np.nan, np.nan, "NO_CHANGE")
    fraction = float(variance[0]/total)
    projection = centered @ directions[0]
    direction = projection[-1]-projection[0]
    if (fraction < conf["min_pca_variance_fraction"] or
            abs(direction) <= conf["direction_relative_tolerance"]*np.ptp(projection)):
        return Monotonicity(np.nan, fraction, "UNSTABLE_PCA_DIRECTION")
    delta = np.diff(projection)*np.sign(direction)
    reverse = max(0.0, float(-delta[delta < 0].sum()/np.abs(delta).sum()))
    return Monotonicity(reverse, fraction, "SCORE_ONLY_HUMAN_DECISION")


def summarize(wells: pd.DataFrame, blanks: pd.DataFrame | None,
              conf: dict[str, Any]) -> pd.DataFrame:
    """Rank complete non-rejected compositions by total pH-ordered UV length."""
    rows = []
    for name, group in wells.groupby("composition", sort=True):
        usable = group[group.qc_status != "reject"]
        complete = len(usable) == len(group)
        means = usable.groupby("pH", sort=True)[["u", "v"]].mean()
        points = means.to_numpy()
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points)>1 else np.nan
        mono = monotonicity(points, conf)
        repeat_counts = usable.groupby("pH").size()
        repeated = len(repeat_counts)>0 and (repeat_counts >= 2).all()
        variance = usable.groupby("pH")[["u", "v"]].var(ddof=1).sum(axis=1, min_count=2)
        repeat_sd = float(np.sqrt(variance.mean())) if repeated else np.nan
        blank_sd, blank_n, blank_status = np.nan, 0, "MISSING_SEPARATE_BLANK"
        if blanks is not None:
            all_blanks = blanks[blanks.composition == name]
            b = all_blanks[all_blanks.qc_status != "reject"]
            blank_n = len(b)
            if all_blanks.qc_status.eq("reject").any():
                blank_status = "BLANK_REJECTED_REACQUIRE"
            elif blank_n >= conf["blank_min_repeats"]:
                blank_sd = float(np.sqrt(b[["u", "v"]].var(ddof=1).sum()))
                blank_status = "OK" if blank_sd > conf["zero_tolerance"] else "ZERO_NOISE_UNRESOLVED"
            else:
                blank_status = "INSUFFICIENT_BLANK_REPEATS"
        ratio = length/blank_sd if blank_status == "OK" else np.nan
        rows.append(dict(composition=name, total_uv_length=length,
                         reverse_fraction=mono.reverse_fraction,
                         pca_variance_fraction=mono.pca_variance_fraction,
                         monotonicity_status=mono.status, repeat_sd=repeat_sd,
                         blank_sd=blank_sd, blank_n=blank_n, length_over_noise=ratio,
                         blank_status=blank_status, rejected_wells=len(group)-len(usable),
                         composition_status="COMPLETE" if complete else "INCOMPLETE_REJECTED_WELLS",
                         final_selection="HUMAN_DECISION_REQUIRED"))
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    eligible = result.composition_status.eq("COMPLETE") & result.total_uv_length.notna()
    result["length_rank"] = np.nan
    result.loc[eligible, "length_rank"] = result.loc[eligible, "total_uv_length"].rank(
        ascending=False, method="min")
    return result.sort_values(["length_rank", "composition"], na_position="last")
