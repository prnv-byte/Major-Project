"""Charts from benchmarks/results/benchmark_results.json. Re-runnable without repeating the benchmarks:
    python benchmarks/make_charts.py
Only rows with status "ok" are plotted; failed variants appear as "fail" cells in the precision heatmaps."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"financial": "#2dd4bf", "medical": "#7c6cf5"}


def med(xs):
    return statistics.median(xs)


def quart(xs):
    q = statistics.quantiles(sorted(xs), n=4) if len(xs) >= 2 else [xs[0], xs[0], xs[0]]
    return q[0], q[2]


def load(out_dir: Path) -> list:
    return json.loads((out_dir / "benchmark_results.json").read_text())["rows"]


def fig_model_size(rows: list, out_dir: Path) -> Path | None:
    data = [r for r in rows if r["axis"] == "model_size" and r["status"] == "ok"]
    if not data:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = [("Proof generation time (s, median, IQR bars)", "prove_s", 1.0), ("Verification time (s, median)", "verify_s", 1.0),
              ("Proof size (bytes, JSON)", None, 1.0)]
    for ax, (title, key, _) in zip(axes, panels):
        for domain in sorted({r["domain"] for r in data}):
            pts = sorted((r for r in data if r["domain"] == domain), key=lambda r: r["n_params"])
            x = [r["n_params"] for r in pts]
            if key:
                y = [med(r["raw"][key]) for r in pts]
                lo = [m - quart(r["raw"][key])[0] for m, r in zip(y, pts)]
                hi = [quart(r["raw"][key])[1] - m for m, r in zip(y, pts)]
                ax.errorbar(x, y, yerr=[lo, hi], marker="o", capsize=3, color=COLORS.get(domain), label=domain)
            else:
                y = [r["proof_json_bytes"] for r in pts]
                ax.plot(x, y, marker="o", color=COLORS.get(domain), label=domain)
            for xi, yi, r in zip(x, y, pts):
                ax.annotate(r["variant"], (xi, yi), textcoords="offset points", xytext=(4, 5), fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("Model parameters")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    path = out_dir / "fig_model_size.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def heat(ax, rows, domain, value, title, fmt):
    sub = [r for r in rows if r["axis"] == "precision" and r["domain"] == domain]
    ins = sorted({r["input_scale"] for r in sub})
    pars = sorted({r["param_scale"] for r in sub})
    grid = [[None] * len(ins) for _ in pars]
    for r in sub:
        grid[pars.index(r["param_scale"])][ins.index(r["input_scale"])] = r
    vals = [[(value(r) if r and r["status"] == "ok" else float("nan")) for r in row] for row in grid]
    im = ax.imshow(vals, origin="lower", cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(ins)), ins)
    ax.set_yticks(range(len(pars)), pars)
    ax.set_xlabel("input scale")
    ax.set_ylabel("parameter scale")
    ax.set_title(f"{domain}: {title}", fontsize=10)
    for yi, row in enumerate(grid):
        for xi, r in enumerate(row):
            txt = fmt(value(r)) if r and r["status"] == "ok" else "fail"
            ax.text(xi, yi, txt, ha="center", va="center", fontsize=8, color="white" if r and r["status"] == "ok" else "#f87171")
    plt.colorbar(im, ax=ax, fraction=.046)


def fig_precision(rows: list, out_dir: Path) -> Path | None:
    domains = sorted({r["domain"] for r in rows if r["axis"] == "precision"})
    if not domains:
        return None
    fig, axes = plt.subplots(len(domains), 3, figsize=(16, 4 * len(domains)), squeeze=False)
    for i, d in enumerate(domains):
        heat(axes[i][0], rows, d, lambda r: r["claim_flips"] if r else 0, "claim flips (of records checked)", lambda v: f"{int(v)}")
        heat(axes[i][1], rows, d, lambda r: med(r["raw"]["prove_s"]) if r else 0, "prove time (s)", lambda v: f"{v:.2f}")
        heat(axes[i][2], rows, d, lambda r: r["max_abs_score_error"] if r else 0, "max score error (logit)", lambda v: f"{v:.1e}")
    fig.tight_layout()
    path = out_dir / "fig_precision.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_circuit_size(rows: list, out_dir: Path) -> Path | None:
    data = [r for r in rows if r["status"] == "ok" and r.get("logrows")]
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for domain in sorted({r["domain"] for r in data}):
        pts = [r for r in data if r["domain"] == domain]
        ax.scatter([r["logrows"] for r in pts], [med(r["raw"]["prove_s"]) for r in pts], color=COLORS.get(domain), label=domain, alpha=.8)
    ax.set_xlabel("logrows (circuit size parameter)")
    ax.set_ylabel("Proof generation time (s, median)")
    ax.set_yscale("log")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    path = out_dir / "fig_circuit_size.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_all(out_dir: Path) -> list:
    rows = load(out_dir)
    made = [f(rows, out_dir) for f in (fig_model_size, fig_precision, fig_circuit_size)]
    return [p for p in made if p]


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmarks" / "results"
    for p in make_all(out):
        print("wrote", p)
