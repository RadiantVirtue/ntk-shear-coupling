import hashlib

import numpy as np
import pandas as pd

from src import analysis, pipeline


def digest(run_dir, names):
    return {n: hashlib.sha256((run_dir / n).read_bytes()).hexdigest() for n in names}


def test_analysis_reproducible(tiny_run):
    pipeline.analyse(tiny_run, make_figures=True)
    names = [p.relative_to(tiny_run).as_posix() for p in list(tiny_run.glob("*.csv")) + list(tiny_run.glob("tables/*.csv")) + list(tiny_run.glob("figures/*.csv"))]
    first = digest(tiny_run, names)
    pipeline.analyse(tiny_run, make_figures=True)
    assert digest(tiny_run, names) == first
    assert {"summary.csv", "effects.csv", "alignment.csv"} <= set(names)


def test_measure_row_counts(tiny_run):
    from src.common import read_frame

    m = read_frame(tiny_run / "measure")
    one = m[(m["pair_seed"] == 0) & (m["condition"] == "clean") & (m["checkpoint"] == "init") & (m["direction"] == "shear")]
    assert len(one) == 30 * 8


def test_t_interval_and_conclusion():
    d = np.array([1.0, 2.0, 3.0, 4.0])
    sd, lo, hi = analysis.t_interval(d, 0.95)
    assert abs(sd - d.std(ddof=1)) < 1e-12 and lo < d.mean() < hi
    assert analysis.conclusion(0.1, 0.5, 0.05).startswith("Label-dependent")
    assert analysis.conclusion(-0.01, 0.01, 0.05).startswith("Effect bounded")
    assert analysis.conclusion(-0.5, 0.5, 0.05) == "Inconclusive"


def test_required_pairs_monotone_in_sd():
    acfg = {"half_width_fraction": 0.5, "ci_level": 0.95, "n_pairs_min": 5, "n_pairs_max": 500}
    assert pipeline.required_pairs(0.002, 0.003, acfg) < pipeline.required_pairs(0.004, 0.003, acfg)
