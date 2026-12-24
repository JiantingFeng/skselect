"""Refresh the four machine-derived tables in the benchmark guide."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/benchmarks.md"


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
        "| Target q | Knockoff | Knockoff+ | CPI |",
        "| ---: | ---: | ---: | ---: |",
    ]
    rates = {
        (r["target_q"], r["method"]): f"{r['fdr_mean']:.3f} / {r['power_mean']:.3f}"
        for r in results["fdr_calibration"]
    }
    for q in sorted({q for q, _ in rates}):
        cells = [rates[q, m] for m in ("knockoffs", "knockoffs_plus", "cpi")]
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
        "backends": "\n".join(backends),
        "calibration": "\n".join(calibration),
        "runtime": "\n".join(runtime),
    }


def render() -> str:
    body = GUIDE.read_text()
    for key, table in tables().items():
        marker = f"<!-- {key} -->"
        end = f"<!-- /{key} -->"
        if body.count(marker) != 1:
            raise ValueError(
                f"Missing or duplicate table marker in {GUIDE.name}: {key}"
            )
        body = re.sub(
            f"{marker}(?:.*?{end})?", f"{marker}\n\n{table}\n\n{end}", body, flags=re.S
        )
    return body


if __name__ == "__main__":
    GUIDE.write_text(render())
