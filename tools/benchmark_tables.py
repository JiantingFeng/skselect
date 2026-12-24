"""Regenerate the tables in the benchmark and paired comparison guides."""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/benchmarks.md"
COMPARISON = ROOT / "docs/gain_comparison.md"


def paired_proxy_difference() -> str:
    """Estimate CPI minus gain on complete, matched datasets, in percentage points."""
    path = ROOT / "benchmarks/results/replicates.jsonl"
    samples: dict[int, dict[str, float]] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["suite"] == "A" and r["rho"] == 0.95:
            samples.setdefault(r["seed"], {})[r["method"]] = r["collinear_fpr"]
    if len(samples) != 12:
        raise ValueError("Expected 12 matched datasets")
    diff = [100 * (v["cpi"] - v["gain"]) for v in samples.values()]
    mean = statistics.mean(diff)
    se = statistics.stdev(diff) / len(diff) ** 0.5
    margin = t.ppf(0.975, df=len(diff) - 1) * se
    return (
        f"The mean difference was **{mean:.1f} percentage points** "
        f"(approximate 95% interval {mean - margin:.1f} to {mean + margin:.1f} points)."
    )


def tables() -> dict[str, str]:
    results = json.loads(
        (ROOT / "benchmarks/results/benchmark_results.json").read_text()
    )
    sweep = [
        "| Method at ρ = 0.95 | Power ± SE | FDR ± SE | Proxy FPR ± SE | F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in results["collinearity_summary"]:
        if row["rho"] != 0.95:
            continue
        values = [
            f"{row[k + '_mean']:.3f} ± {row[k + '_se']:.3f}"
            for k in ("power", "fdr", "collinear_fpr")
        ]
        sweep.append(
            f"| `{row['method']}` | {' | '.join(values)} | {row['f1_mean']:.3f} |"
        )
    backends = [
        "| Backend | Method | Power | FDR | Proxy FPR |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in results["backend_comparison"]:
        backends.append(
            f"| `{row['backend']}` | `{row['method']}` | {row['power_mean']:.3f} | "
            f"{row['fdr_mean']:.3f} | {row['collinear_fpr_mean']:.3f} |"
        )
    calibration = [
        "| Target q | Knockoff | Knockoff+ | CPI | Modified FDR (Knockoff) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    modified: dict[float, list[float]] = {}
    for line in (ROOT / "benchmarks/results/replicates.jsonl").read_text().splitlines():
        run = json.loads(line)
        if run["suite"] == "B" and run["method"] == "knockoffs":
            q = run["target_q"]
            selected = run["selected"]
            false = sum(j >= 12 for j in selected)
            modified.setdefault(q, []).append(false / (len(selected) + 1 / q))
    rates = {
        (r["target_q"], r["method"]): f"{r['fdr_mean']:.3f} / {r['power_mean']:.3f}"
        for r in results["fdr_calibration"]
    }
    for q in sorted({q for q, _ in rates}):
        cells = [rates[q, m] for m in ("knockoffs", "knockoffs_plus", "cpi")]
        if len(modified[q]) != 16:
            raise ValueError(f"Incomplete calibration at q={q}")
        cells.append(f"{statistics.mean(modified[q]):.3f}")
        calibration.append(f"| {q:.2f} | {' | '.join(cells)} |")
    runtime = [
        "| Method | 500 × 50 | 1,500 × 100 | 3,000 × 200 |",
        "| --- | ---: | ---: | ---: |",
    ]
    timings = results["runtime_profile"]
    for method in dict.fromkeys(r["method"] for r in timings):
        times = [f"{r['time_s']:.2f}" for r in timings if r["method"] == method]
        runtime.append(f"| `{method}` | {' | '.join(times)} |")

    return {
        "sweep": "\n".join(sweep),
        "paired": paired_proxy_difference(),
        "backends": "\n".join(backends),
        "calibration": "\n".join(calibration),
        "runtime": "\n".join(runtime),
    }


def gain_tables() -> dict[str, str]:
    """Use all paired runs, including predictions made after an empty selection."""
    records = json.loads((ROOT / "benchmarks/results/gain_synthetic.json").read_text())
    real = json.loads((ROOT / "benchmarks/results/gain_real.json").read_text())
    names = {
        "native_gain": "Avg. gain",
        "total_gain": "Total gain",
        "matched_gain": "Gain @ k",
        "cpi": "CPI",
        "full_gain": "Gain, all rows",
    }
    synth = [
        "| Rule | Signals | Proxies | Noise | Empirical FDR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    sweep = [
        "| ρ | Avg. gain | Total gain | Gain @ k | CPI | Gain, all rows |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rho in sorted({r["rho"] for r in records}):
        group = [r for r in records if r["rho"] == rho]
        row = [f"{rho:.2f}"]
        for key, label in names.items():
            selections = [r["methods"][key] for r in group]
            s, p, n = (
                sum(r[k] for r in selections) for k in ("signals", "proxies", "noise")
            )
            row.append(f"{s / len(group):.2f} / {p / len(group):.2f}")
            if rho == 0.95:
                fdr = statistics.mean(
                    (r["proxies"] + r["noise"]) / max(1, len(r["selected"]))
                    for r in selections
                )
                synth.append(f"| {label} | {s} | {p} | {n} | {fdr:.3f} |")
        sweep.append("| " + " | ".join(row) + " |")
    data = [
        "| Rule | Diabetes RMSE | Wisconsin AUC | Sonar AUC | Ozone RMSE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("all", "All columns"),
        ("native_gain", "Avg. gain"),
        ("total_gain", "Total gain"),
        ("rfe", "RFE"),
        ("null_importance", "Null importance"),
        ("boruta_shap", "Boruta-SHAP"),
        ("cpi", "CPI"),
    ):
        row = [label]
        for dataset in real:
            scores = [fold["methods"][key] for fold in dataset["folds"]]
            average = statistics.mean(f["score"] for f in scores)
            width = statistics.mean(len(f["selected"]) for f in scores)
            digits = 4 if dataset["metric"] == "auc" else 2
            row.append(f"{average:.{digits}f} / {width:.1f}")
        data.append("| " + " | ".join(row) + " |")
    return {
        "gain-synthetic": "\n".join(synth),
        "gain-sweep": "\n".join(sweep),
        "gain-real": "\n".join(data),
    }


def render(guide: Path = GUIDE) -> str:
    body = guide.read_text()
    for key, table in (tables() if guide == GUIDE else gain_tables()).items():
        marker = f"<!-- {key} -->"
        end = f"<!-- /{key} -->"
        if body.count(marker) != 1:
            raise ValueError(
                f"Missing or duplicate table marker in {guide.name}: {key}"
            )
        body = re.sub(
            f"{marker}(?:.*?{end})?", f"{marker}\n\n{table}\n\n{end}", body, flags=re.S
        )
    return body


if __name__ == "__main__":
    for page in (GUIDE, COMPARISON):
        page.write_text(render(page))
