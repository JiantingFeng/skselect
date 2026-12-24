"""Recompute benchmark statistics from stored selections without refitting models."""

import csv
import json
import statistics
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks/results"


def test_masks_reproduce_every_summary_cell():
    summaries = json.loads((RESULTS / "benchmark_results.json").read_text())
    runs = [
        json.loads(line)
        for line in (RESULTS / "replicates.jsonl").read_text().splitlines()
    ]
    assert len(runs) == 990
    specs = [
        ("A", "collinearity_summary", ("rho", "method"), 12, 50),
        ("A2", "backend_comparison", ("backend", "method"), 8, 15),
        ("B", "fdr_calibration", ("target_q", "method"), 16, 15),
        ("C", "runtime_profile", ("n_samples", "n_features", "method"), 1, 30),
    ]
    for suite, name, keys, n, cells in specs:
        m = 12 if suite == "B" else 10
        assert len(summaries[name]) == cells
        with (RESULTS / f"{name}.csv").open(newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        assert len(rows) == cells
        for row, exported in zip(summaries[name], rows, strict=True):
            assert {k: str(v) for k, v in row.items()} == exported
            subset = [
                r
                for r in runs
                if r["suite"] == suite and all(r[k] == row[k] for k in keys)
            ]
            assert len(subset) == len({r["seed"] for r in subset}) == n
            for run in subset:
                idx = set(run["selected"])
                assert len(idx) == run["n_selected"] == len(run["selected"])
                assert idx <= set(
                    range(run.get("n_features", 60 if suite == "B" else 80))
                )
                tp = len(idx.intersection(range(m)))
                fp = len(idx) - tp
                assert run["power"] == pytest.approx(tp / m)
                assert run["fdr"] == pytest.approx(fp / max(1, len(idx)))
                assert run["f1"] == pytest.approx(2 * tp / (m + len(idx)))
                assert run["collinear_fpr"] == pytest.approx(
                    len(idx.intersection(range(m, 20))) / (20 - m)
                )
            for field in (
                "power",
                "fdr",
                "collinear_fpr",
                "n_selected",
                "f1",
                "time_s",
            ):
                values = [r[field] for r in subset]
                if n > 1:
                    assert row[field + "_mean"] == pytest.approx(
                        statistics.mean(values)
                    )
                    assert row[field + "_se"] == pytest.approx(
                        statistics.stdev(values) / n**0.5
                    )
                elif field in row:
                    assert row[field] == values[0]


def test_folds_match_reported_scores_and_unforced_counts():
    results = json.loads((RESULTS / "real_data.json").read_text())
    report = (RESULTS.parents[1] / "docs/real_data.md").read_text()
    assert {r["dataset"] for r in results} == {
        "diabetes",
        "wisconsin",
        "sonar",
        "ozone",
    }
    assert sum(len(r["results"]) for r in results) == 13
    for dataset in results:
        for row in dataset["results"]:
            folds = row["folds"]
            assert len(folds) == 5
            scores = [f["score"] for f in folds]
            assert row["mean"] == pytest.approx(statistics.mean(scores))
            assert row["fold_sd"] == pytest.approx(statistics.stdev(scores))
            assert row["mean_selected"] == statistics.mean(
                len(f["selected"]) for f in folds
            )
            assert row["empty_before_floor"] == sum(f["raw_count"] == 0 for f in folds)
            precision = 2 if dataset["metric"] == "rmse" else 4
            interval = f"{row['mean']:.{precision}f} ± {row['fold_sd']:.{precision}f}"
            empty = "—" if row["method"] == "all" else f"{row['empty_before_floor']}/5"
            assert f"| {interval} | {row['mean_selected']:.1f} | {empty} |" in report
            for fold in folds:
                assert len(fold["selected"]) == max(1, fold["raw_count"])
                assert fold["n_train"] + fold["n_test"] <= dataset["n"]


def test_gain_comparison_uses_matched_width_and_measured_counts():
    runs = json.loads((RESULTS / "gain_synthetic.json").read_text())
    assert len(runs) == 60
    expected = {
        (rho, 1000 * round(100 * rho) + i)
        for rho in (0.0, 0.5, 0.85, 0.9, 0.95)
        for i in range(12)
    }
    assert {(r["rho"], r["seed"]) for r in runs} == expected
    for run in runs:
        choices = run["methods"]
        assert choices.keys() == {
            "native_gain",
            "total_gain",
            "matched_gain",
            "cpi",
            "full_gain",
        }
        assert len(choices["matched_gain"]["selected"]) == len(
            choices["cpi"]["selected"]
        )
        for result in choices.values():
            selected = set(result["selected"])
            assert selected <= set(range(80))
            assert len(selected) == len(result["selected"])
            assert result["signals"] == len(selected.intersection(range(10)))
            assert result["proxies"] == len(selected.intersection(range(10, 20)))
            assert result["noise"] == len(selected.intersection(range(20, 80)))

    for key in ("cpi", "native_gain", "matched_gain"):
        cases = [r["methods"][key] for r in runs if r["rho"] == 0.95]
        counts = [sum(r[k] for r in cases) for k in ("signals", "proxies", "noise")]
        formatted = "| " + " | ".join(map(str, counts)) + " |"
        for page in ("docs/index.md", "README.md"):
            markdown = (RESULTS.parents[1] / page).read_text()
            assert formatted in markdown.replace("**", "")


def test_gain_comparison_uses_all_real_folds():
    datasets = json.loads((RESULTS / "gain_real.json").read_text())
    baseline = json.loads((RESULTS / "real_data.json").read_text())
    originals = {d["dataset"]: d for d in baseline}
    assert [d["dataset"] for d in datasets] == [
        "diabetes",
        "wisconsin",
        "sonar",
        "ozone",
    ]
    for ds in datasets:
        ref = originals[ds["dataset"]]
        assert len(ds["folds"]) == 5
        for i, fold in enumerate(ds["folds"]):
            original = ref["results"][0]["folds"][i]
            for key in ("n_train", "n_test", "fold"):
                assert fold[key] == original[key]
            assert fold["methods"].keys() == {
                "all",
                "native_gain",
                "total_gain",
                "rfe",
                "null_importance",
                "boruta_shap",
                "cpi",
            }
            names = fold["methods"]["all"]["selected"]
            assert len(names) == ref["p"]
            for row in fold["methods"].values():
                assert set(row["selected"]) <= set(names)
                assert row["score"] >= 0
                if ds["metric"] == "auc":
                    assert row["score"] <= 1
                    if not row["selected"]:
                        assert row["score"] == 0.5
