"""Known ordering, reversals and missing-blank handling."""

import numpy as np
import pandas as pd

from colorimetry.selection import monotonicity, summarize


def test_known_reverse_fraction_and_degenerate_paths(config):
    conf = config["selection"]
    points = np.array([[0,0],[2,0],[1,0],[3,0]],float)
    assert monotonicity(points,conf).reverse_fraction == 1/5
    assert monotonicity(points[::-1],conf).reverse_fraction == 1/5
    assert monotonicity(np.zeros((4,2)),conf).status == "NO_CHANGE"
    circle = np.array([[1,0],[0,1],[-1,0],[0,-1],[1,0]],float)
    assert monotonicity(circle,conf).status == "UNSTABLE_PCA_DIRECTION"


def test_known_rank_and_no_inferred_blank(config):
    records = []
    for comp, scale in [("A",2),("B",1)]:
        for ph in [6,7,8]:
            for repeat in [1,2,3]:
                records.append(dict(composition=comp,pH=ph,repeat=repeat,u=scale*ph,v=0,
                                    qc_status="pass"))
    wells = pd.DataFrame(records)
    summary = summarize(wells,None,config["selection"])
    assert list(summary.composition) == ["A","B"]
    assert summary.length_over_noise.isna().all()
    assert summary.blank_status.eq("MISSING_SEPARATE_BLANK").all()
    assert summary.reverse_fraction.eq(0).all()
    assert summary.final_selection.eq("HUMAN_DECISION_REQUIRED").all()
    wells.loc[0,"qc_status"] = "reject"
    summary = summarize(wells,None,config["selection"]).set_index("composition")
    assert np.isnan(summary.loc["A","length_rank"])
    assert summary.loc["A","rejected_wells"] == 1


def test_separate_blank_noise_and_zero_noise(config):
    wells = pd.DataFrame([dict(composition="A",pH=p,repeat=r,u=p*0.01,v=0.1,qc_status="pass")
                          for p in [6,7,8] for r in [1,2,3]])
    blanks = pd.DataFrame([dict(composition="A",u=0.1+e,v=0.1,qc_status="pass")
                           for e in [-0.001,0,0.001]])
    result = summarize(wells,blanks,config["selection"]).iloc[0]
    assert np.isclose(result.blank_sd,0.001)
    assert np.isclose(result.length_over_noise,20)
    blanks.u = 0.1
    result = summarize(wells,blanks,config["selection"]).iloc[0]
    assert result.blank_status == "ZERO_NOISE_UNRESOLVED"
    assert np.isnan(result.length_over_noise)
