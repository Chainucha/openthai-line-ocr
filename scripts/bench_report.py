"""Validate and summarise a benchmark written by scripts/bench_laps.py: python scripts/bench_report.py <out folder>.

Writes <out>/report.md and <out>/summary.json. The data is checked before any speed is reported:

1. Complete: every engine read every page in every lap.
2. Correct: each page's output (its SHA-1) is the same in every lap and on both engines.
3. Machine state: the CPU's effective clock during each read (from clock.csv, typeperf's % Processor Performance)
   is about the same for both engines, and no other program loaded the CPU (% Processor Time). Reads taken while
   the whole machine was above --max-load % (one busy thread of 20 is 5 %) are set aside: checks 4-6 and the
   result use the clean reads, and the result over all reads is shown beside it.
4. Outliers: per engine and page, a read more than 3.5 robust z-scores from the page's median (MAD-based), and how
   many of them coincide with outside load.
5. Stable: each page's spread over laps (CV), and odd laps against even laps (split-half): the ratio must agree.
6. No drift: time against lap number and against position in the lap (Spearman, permutation p-value).
Then the result: per page medians and the TS/Python ratio, and the geometric-mean ratio over pages with a 95 %
bootstrap interval (laps resampled within each page, then pages resampled).
Needs numpy only.
"""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
MAX_LOAD = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
RNG = np.random.default_rng(7)
BOOT, PERM = 5000, 5000
ENGINES = ("python", "ts")

rows = list(csv.DictReader((OUT / "laps.csv").open(encoding="utf-8")))
for r in rows:
    for k in ("lap", "order", "start", "end", "chars"):
        r[k] = int(r[k])
    for k in ("ms", "model_ms"):
        r[k] = float(r[k])
pages = sorted({r["page"] for r in rows})
laps = sorted({r["lap"] for r in rows})


def clock_samples() -> list[tuple[float, float, float]]:
    path = OUT / "clock.csv"
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            try:
                t = datetime.strptime(row[0], "%m/%d/%Y %H:%M:%S.%f").timestamp() * 1000
                out.append((t, float(row[1]), float(row[2])))
            except (ValueError, IndexError):
                continue
    return out


clock = clock_samples()
for r in rows:
    # Samples are 1 s apart; take those within half a second of the read.
    near = [(p, u) for t, p, u in clock if r["start"] - 500 <= t <= r["end"] + 500]
    r["clock"] = float(np.mean([p for p, _ in near])) if near else float("nan")
    r["cpu"] = float(np.mean([u for _, u in near])) if near else float("nan")

everything = rows
by = {(e, p): sorted((r for r in rows if r["engine"] == e and r["page"] == p), key=lambda r: r["lap"])
      for e in ENGINES for p in pages}
checks: list[tuple[str, str, str]] = []  # (check, PASS/WARN, detail)


def rank(v: np.ndarray) -> np.ndarray:
    order = v.argsort(kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    for x in np.unique(v):  # average ranks for ties
        m = v == x
        r[m] = r[m].mean()
    return r


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman's rho and a two-sided permutation p-value."""
    rx, ry = rank(x), rank(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    perm = np.array([np.corrcoef(rx, RNG.permutation(ry))[0, 1] for _ in range(PERM)])
    return rho, float((np.abs(perm) >= abs(rho)).mean())


# 1. Complete.
expected = len(ENGINES) * len(pages) * len(laps)
missing = [(e, p, l) for e in ENGINES for p in pages for l in laps
           if not any(r["lap"] == l for r in by[(e, p)])]
checks.append(("1. Complete", "PASS" if not missing and len(rows) == expected else "WARN",
               f"{len(rows)} of {expected} reads ({len(ENGINES)} engines x {len(pages)} pages x {len(laps)} laps)"
               + (f"; missing {missing[:5]}" if missing else "")))

# 2. Correct: one output per page across laps and engines.
outputs = {p: {r["sha1"] for e in ENGINES for r in by[(e, p)]} for p in pages}
unstable = {e: [p for p in pages if len({r["sha1"] for r in by[(e, p)]}) > 1] for e in ENGINES}
differ = [p for p in pages if len(outputs[p]) > 1]
checks.append(("2. Same output in every lap", "PASS" if not any(unstable.values()) else "WARN",
               "; ".join(f"{e}: {len(unstable[e])} pages vary" for e in ENGINES)))
checks.append(("2. Same output on both engines", "PASS" if not differ else "WARN",
               f"{len(pages) - len(differ)} of {len(pages)} pages identical" + (f"; differ: {differ}" if differ else "")))

# 3. Machine state.
clk = {e: np.array([r["clock"] for r in rows if r["engine"] == e]) for e in ENGINES}
cpu = np.array([r["cpu"] for r in rows])
if clock:
    med = {e: float(np.nanmedian(clk[e])) for e in ENGINES}
    gap = abs(med["ts"] - med["python"]) / max(med.values())
    checks.append(("3. Same CPU clock for both engines", "PASS" if gap <= 0.05 else "WARN",
                   "median effective clock " + ", ".join(f"{e} {med[e]:.0f}%" for e in ENGINES)
                   + f" of base (differ by {gap * 100:.1f} %, limit 5 %)"))
    busy = float(np.nanmean(cpu > 15))
    checks.append(("3. No other load", "PASS" if busy <= 0.05 else "WARN",
                   f"whole-machine CPU during reads: median {np.nanmedian(cpu):.1f} % (one busy thread of 20 is 5 %);"
                   f" {busy * 100:.1f} % of reads above 15 %"))
else:
    checks.append(("3. Machine state", "WARN", "no clock.csv (typeperf is Windows only): clock not checked"))

# From here on: clean reads only (no outside load), when the load was measured.
loaded = [r for r in rows if not np.isnan(r["cpu"]) and r["cpu"] > MAX_LOAD]
all_by = by
if clock:
    rows = [r for r in rows if r not in loaded]
    by = {k: [r for r in v if r not in loaded] for k, v in by.items()}
thin = [k for k, v in by.items() if len(v) < max(3, len(laps) // 2)]
if clock:
    checks.append(("3. Enough clean reads", "PASS" if not thin else "WARN",
                   f"{len(loaded)} of {len(everything)} reads set aside for outside load above {MAX_LOAD:.0f} %; "
                   f"fewest clean laps for a page: {min(len(v) for v in by.values())} of {len(laps)}"))

# 4. Outliers (robust z on each engine x page), found in all reads, then matched against the outside load.
flagged = []
for (e, p), rs in all_by.items():
    x = np.array([r["ms"] for r in rs])
    mad = np.median(np.abs(x - np.median(x)))
    if mad == 0:
        continue
    z = 0.6745 * (x - np.median(x)) / mad
    flagged += [(e, p, rs[i]["lap"], rs[i]["ms"], float(z[i]), rs[i] in loaded) for i in np.where(np.abs(z) > 3.5)[0]]
unexplained = [f for f in flagged if not f[5]]
checks.append(("4. Outliers (|robust z| > 3.5)", "PASS" if len(unexplained) <= 0.02 * len(everything) else "WARN",
               f"{len(flagged)} of {len(everything)} reads; {len(flagged) - len(unexplained)} of them under outside load"
               f" (set aside), {len(unexplained)} not ({len(unexplained) / len(everything) * 100:.1f} %, limit 2 %)"))

# 5. Stable.
cv = {e: np.array([np.std([r["ms"] for r in by[(e, p)]], ddof=1) / np.mean([r["ms"] for r in by[(e, p)]])
                   for p in pages]) * 100 for e in ENGINES}
checks.append(("5. Spread over laps (CV)", "PASS" if max(np.median(cv[e]) for e in ENGINES) <= 10 else "WARN",
               "; ".join(f"{e}: median {np.median(cv[e]):.1f} %, worst {cv[e].max():.1f} %" for e in ENGINES)))


def page_median(e: str, p: str, lap_filter=lambda l: True) -> float:
    return float(np.median([r["ms"] for r in by[(e, p)] if lap_filter(r["lap"])]))


def geo_ratio(lap_filter=lambda l: True) -> float:
    return float(np.exp(np.mean([np.log(page_median("ts", p, lap_filter) / page_median("python", p, lap_filter))
                                 for p in pages])))


odd, even = geo_ratio(lambda l: l % 2 == 1), geo_ratio(lambda l: l % 2 == 0)
split = abs(odd - even) / ((odd + even) / 2)
checks.append(("5. Odd laps against even laps", "PASS" if split <= 0.05 else "WARN",
               f"TS/Python {odd:.3f} (odd) and {even:.3f} (even), differ by {split * 100:.1f} % (limit 5 %)"))

# 6. Drift: time (as a share of its page's median) against lap and against position in the lap.
for what, key in (("lap number", "lap"), ("position in the lap", "order")):
    parts = []
    worst = 1.0
    for e in ENGINES:
        rs = [r for r in rows if r["engine"] == e]
        norm = np.array([r["ms"] / page_median(e, r["page"]) for r in rs])
        rho, pval = spearman(np.array([r[key] for r in rs], float), norm)
        worst = min(worst, pval if abs(rho) >= 0.2 else 1.0)
        parts.append(f"{e} rho {rho:+.2f} (p {pval:.3f})")
    checks.append((f"6. No drift with {what}", "PASS" if worst >= 0.01 else "WARN",
                   "; ".join(parts) + " (WARN when |rho| >= 0.2 and p < 0.01)"))

# Clock sensitivity: how much time follows the clock (explains residual spread).
sens = []
if clock:
    for e in ENGINES:
        rs = [r for r in rows if r["engine"] == e and not np.isnan(r["clock"])]
        norm = np.array([r["ms"] / page_median(e, r["page"]) for r in rs])
        rho, pval = spearman(np.array([r["clock"] for r in rs]), norm)
        sens.append(f"{e} rho {rho:+.2f} (p {pval:.3f})")

# Result.
per_page = []
for p in pages:
    py, ts = [np.array([r["ms"] for r in by[(e, p)]]) for e in ENGINES]
    pym, tsm = [np.array([r["model_ms"] for r in by[(e, p)]]) for e in ENGINES]
    boot = np.array([np.median(RNG.choice(ts, len(ts))) / np.median(RNG.choice(py, len(py))) for _ in range(BOOT)])
    per_page.append({
        "page": p, "python_s": np.median(py) / 1000, "ts_s": np.median(ts) / 1000,
        "ratio": float(np.median(ts) / np.median(py)), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "python_net_s": np.median(pym) / 1000, "ts_net_s": np.median(tsm) / 1000,
        "python_cv": float(np.std(py, ddof=1) / np.mean(py) * 100), "ts_cv": float(np.std(ts, ddof=1) / np.mean(ts) * 100),
    })
samples = {(e, p): np.array([r["ms"] for r in by[(e, p)]]) for e in ENGINES for p in pages}
boot = []
for _ in range(BOOT):
    chosen = RNG.choice(pages, len(pages))
    boot.append(np.exp(np.mean([np.log(np.median(RNG.choice(samples[("ts", p)], len(samples[("ts", p)])))
                                       / np.median(RNG.choice(samples[("python", p)], len(samples[("python", p)]))))
                                for p in chosen])))
overall = geo_ratio()
overall_all = float(np.exp(np.mean([np.log(np.median([r["ms"] for r in all_by[("ts", p)]])
                                          / np.median([r["ms"] for r in all_by[("python", p)]])) for p in pages])))
ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
slower = sum(r["ratio"] > 1 for r in per_page)
total = {e: sum(page_median(e, p) for p in pages) / 1000 for e in ENGINES}
net = {e: sum(float(np.median([r["model_ms"] for r in by[(e, p)]])) for p in pages) / 1000 for e in ENGINES}

summary = {
    "checks": [{"check": c, "result": s, "detail": d} for c, s, d in checks],
    "outliers": [{"engine": e, "page": p, "lap": l, "ms": m, "z": z, "outside_load": ld} for e, p, l, m, z, ld in flagged],
    "clock_sensitivity": sens,
    "ratio_geomean": overall, "ratio_ci95": ci, "ratio_geomean_all_reads": overall_all,
    "reads_set_aside": len(loaded), "max_load_pct": MAX_LOAD, "pages_ts_slower": slower, "pages": len(pages), "laps": len(laps),
    "total_s": total, "networks_s": net, "per_page": per_page,
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

L = [f"# Benchmark: Python LineOCR against openthai-line-ocr ({len(laps)} laps x {len(pages)} pages)\n",
     "## Validation\n", "| Check | Result | Detail |", "|---|---|---|"]
L += [f"| {c} | {s} | {d} |" for c, s, d in checks]
if sens:
    L.append(f"\nTime against clock (Spearman, both normalised): {'; '.join(sens)}.")
if flagged:
    L.append("\nOutliers not explained by outside load: " + (", ".join(
        f"{e} {p} lap {l} ({m / 1000:.2f} s, z {z:+.1f})" for e, p, l, m, z, ld in flagged if not ld) or "none"))
L += ["\n## Result\n",
      f"TS / Python, geometric mean over pages: **{overall:.2f}x** (95 % bootstrap interval {ci[0]:.2f}-{ci[1]:.2f}); "
      f"TS slower on {slower} of {len(pages)} pages. Clean reads only ({len(everything) - len(loaded)} of "
      f"{len(everything)}); over all reads, outside load included: {overall_all:.2f}x.",
      f"Sum of per-page medians: Python {total['python']:.1f} s, TS {total['ts']:.1f} s; inside the networks "
      f"{net['python']:.1f} s and {net['ts']:.1f} s.\n",
      "| Page | Python s | TS s | TS / Python (95 % CI) | Networks s (Py / TS) | CV % (Py / TS) |", "|---|---|---|---|---|---|"]
L += [f"| {r['page']} | {r['python_s']:.2f} | {r['ts_s']:.2f} | {r['ratio']:.2f} ({r['ci'][0]:.2f}-{r['ci'][1]:.2f}) | "
      f"{r['python_net_s']:.2f} / {r['ts_net_s']:.2f} | {r['python_cv']:.1f} / {r['ts_cv']:.1f} |" for r in per_page]
(OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
