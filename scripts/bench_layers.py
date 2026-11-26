"""Where each engine's time goes, layer by layer: python scripts/bench_layers.py --help.

Runs one lap of every page per engine, after the same sustained warm-up as scripts/bench_laps.py, under a sampling
profiler: py-spy for iApp's Python LineOCR (Python frames only: time inside OpenCV, NumPy or ONNX Runtime counts
for the Python line that called it; native unwinding costs ~70x on Windows), V8's profiler for this package (started after the
warm-up). Only samples from the timed reads count. Each sample goes to the first layer found walking its stack
from the innermost frame outwards:

  networks       ONNX Runtime: Python's onnxruntime frames; in TS every WebAssembly frame (all of it is ONNX Runtime)
  preprocessing  pixels made ready for the networks: colour conversion, padding, scaling and normalising for the
                 detector, line crops (perspective warp), turns, grey + flatten, scaling and batching for the
                 recognizer, deskew
  postprocessing network output made into results: DB box extraction (threshold, contours, rectangles, offset, box
                 score) and CTC decoding
  page logic     everything else in the engine: orientation and deskew decisions, line splitting's ink scan,
                 reading order, marks, the filter, words, text clean-up
  runtime        the interpreter or JavaScript engine itself: garbage collection, glue outside the engine

Profiling changes how fast the code runs (on Windows, V8's 1 ms sampling makes the WebAssembly run up to 1.7x
faster), so the profiled lap gives each layer's SHARE only. Seconds are those shares times the unprofiled medians in
<out>/summary.json from scripts/bench_report.py, when it exists. The shares are checked: the profiler's network
share must match the network time measured with timers, in the profiled lap and in the unprofiled benchmark. The Python rules are tied to line_engine.py at model commit
c765cb8 (line numbers of the steps that share a function); check them before using another commit.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAYERS = ["networks", "preprocessing", "postprocessing", "page logic", "runtime"]

# Python: line_engine.py at c765cb8.
PY_PRE_FUNCS = {"crop_line", "_flatten", "prep_crop", "_deskew"}
PY_POST_FUNCS = {"_ctc_detail", "_ctc", "_mini_box", "_box_score", "_unclip", "order_points"}
PY_PRE_LINES = {("read", 1021), ("read", 1032), ("_read_boxes", 1273), ("_sideways", 1297), ("_upside_down", 1314)}
DETECT_RUN_LINE, REC_RUN_LINE = 889, 973  # _detect_at runs det here; recognize_detail runs rec here

# TypeScript: function names in src/.
TS_PRE = {"rgbaToBgr", "toGray", "padWhite", "rot90", "resizeLinear", "linearTaps", "hrow", "warpCubic",
          "cubicWeights", "warpQuad", "warpAffine", "borderMedian", "flatten", "cropLine", "perspectiveTransform",
          "invert3", "detectAt", "recognize", "deskew"}
TS_POST = {"boxesFromMap", "findContours", "trace", "convexHull", "sklansky", "minAreaRect", "calipers",
           "boxPoints", "contourArea", "arcLength", "offsetPolygon", "boxScore", "ctc", "normalize", "cround"}


def parse_frame(frame: str) -> tuple[str, str, int]:
    """py-spy raw frame "func (file:line)" -> (func, file, line)."""
    name, _, where = frame.rpartition(" (")
    file, _, line = where.rstrip(")").rpartition(":")
    return name, file.replace("\\", "/").rsplit("/", 1)[-1], int(line) if line.isdigit() else 0


def py_layer(frames: list[tuple[str, str, int]]) -> str:
    if any("onnxruntime" in f[1].lower() or "onnxruntime" in f[0].lower() for f in frames):
        return "networks"
    engine = [f for f in frames if f[1] in ("line_engine.py", "thai_norm.py")]
    if not engine:
        return "runtime"
    name, file, line = engine[-1]
    name = name.rsplit(".", 1)[-1]  # py-spy writes methods as Class.method
    if file == "thai_norm.py":
        return "page logic"
    if name in PY_PRE_FUNCS or (name, line) in PY_PRE_LINES:
        return "preprocessing"
    if name in PY_POST_FUNCS:
        return "postprocessing"
    if name == "_detect_at":
        return "preprocessing" if line < DETECT_RUN_LINE else "postprocessing"
    if name == "recognize_detail":
        return "preprocessing" if line < REC_RUN_LINE else "postprocessing"
    return "page logic"


def python_layers(raw: Path, timed_line: int) -> Counter:
    counts: Counter = Counter()
    for row in raw.read_text(encoding="utf-8", errors="replace").splitlines():
        stack, _, n = row.rpartition(" ")
        frames = [parse_frame(f) for f in stack.split(";")]
        if not any(f[0] == "run_lap" and f[1] == "reference.py" and f[2] == timed_line for f in frames):
            continue  # warm-up or start-up
        counts[py_layer(frames)] += int(n)
    return counts


def ts_layers(profile: Path) -> Counter:
    p = json.loads(profile.read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in p["nodes"]}
    parent = {c: n["id"] for n in p["nodes"] for c in n.get("children", [])}
    memo: dict[int, str] = {}

    def layer(node_id: int) -> str:
        if node_id in memo:
            return memo[node_id]
        seen_src, cur, out = False, node_id, None
        while cur is not None:
            frame = nodes[cur]["callFrame"]
            name, url = frame["functionName"], frame["url"]
            if name.startswith("wasm") or url.endswith(".wasm") or url.startswith("wasm"):
                out = "networks"
            elif name in TS_POST and "/src/" in url.replace("\\", "/"):
                out = "postprocessing"
            elif name in TS_PRE and "/src/" in url.replace("\\", "/"):
                out = "preprocessing"
            elif name == "(garbage collector)":
                out = "runtime"
            if out:
                break
            seen_src = seen_src or "/src/" in url.replace("\\", "/")
            cur = parent.get(cur)
        memo[node_id] = out or ("page logic" if seen_src else "runtime")
        return memo[node_id]

    counts: Counter = Counter()
    for sample, dt in zip(p["samples"], p["timeDeltas"]):
        if nodes[sample]["callFrame"]["functionName"] == "(idle)":
            continue
        counts[layer(sample)] += dt
    return counts


def timed_line_of_reference() -> int:
    lines = (HERE / "reference.py").read_text(encoding="utf-8").splitlines()
    return next(i for i, l in enumerate(lines, 1) if l.strip() == "r = ocr.read(images[p])")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("images", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--python", default=sys.executable,
                    help="the Python interpreter itself: py-spy can't see through a launcher (uv run, a uv venv's python.exe)")
    ap.add_argument("--pythonpath", help="site-packages to put on PYTHONPATH, e.g. a venv's, when --python is its base")
    ap.add_argument("--py-spy", default="py-spy")
    ap.add_argument("--warmup-s", type=float, default=20)
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()
    out = a.out / "layers"
    out.mkdir(parents=True, exist_ok=True)
    timings, raw, prof = out / "timings.csv", out / "python.pyspy.txt", out / "ts.cpuprofile"
    if not a.analyze_only:
        timings.unlink(missing_ok=True)
        subprocess.run([*a.py_spy.split(), "record", "--format", "raw", "--rate", "250", "--output", str(raw),
                        "--", a.python, str(HERE / "reference.py"), str(a.model_dir), str(a.images), str(a.out),
                        "--lap", "1", "--csv", str(timings), "--warmup-s", str(a.warmup_s)], check=True,
                       env={**os.environ, **({"PYTHONPATH": a.pythonpath} if a.pythonpath else {})})
        subprocess.run(["node", "--import", "tsx", str(HERE / "parity.ts"), str(a.out), str(a.model_dir), "--lap=1",
                        f"--csv={timings}", f"--warmup-s={a.warmup_s}", f"--profile={prof}"], check=True, cwd=HERE.parent)

    rows = list(csv.DictReader(timings.open(encoding="utf-8")))
    measured = {e: sum(float(r["ms"]) for r in rows if r["engine"] == e) / 1000 for e in ("python", "ts")}
    nets = {e: sum(float(r["model_ms"]) for r in rows if r["engine"] == e) / 1000 for e in ("python", "ts")}
    counts = {"python": python_layers(raw, timed_line_of_reference()), "ts": ts_layers(prof)}
    share = {e: {k: counts[e][k] / sum(counts[e].values()) for k in LAYERS} for e in counts}
    bench = a.out / "summary.json"
    base = json.loads(bench.read_text(encoding="utf-8")) if bench.exists() else None
    total = base["total_s"] if base else measured
    secs = {e: {k: share[e][k] * total[e] for k in LAYERS} for e in counts}
    result = {"profiled_lap_s": measured, "profiled_networks_timed_s": nets, "seconds_from": str(bench) if base else
              "profiled lap", "total_s": total, "share": share, "seconds": secs,
              "samples": {e: sum(counts[e].values()) for e in counts}}
    (out / "layers.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    L = [f"| Layer | Python s | TS s | TS / Python | Python share | TS share |", "|---|---|---|---|---|---|"]
    for k in LAYERS:
        py, ts = secs["python"][k], secs["ts"][k]
        L.append(f"| {k} | {py:.1f} | {ts:.1f} | {ts / py:.1f}x | {share['python'][k] * 100:.1f} % | "
                 f"{share['ts'][k] * 100:.1f} % |" if py else f"| {k} | 0 | {ts:.1f} | - | 0 % | {share['ts'][k] * 100:.1f} % |")
    L.append(f"| total | {total['python']:.1f} | {total['ts']:.1f} | {total['ts'] / total['python']:.1f}x | 100 % | 100 % |")
    L.append("")
    L.append(f"Seconds: shares times {'the unprofiled benchmark medians' if base else 'the profiled lap'}. "
             f"Profiled lap: Python {measured['python']:.1f} s, TS {measured['ts']:.1f} s.")
    for e in ("python", "ts"):
        line = (f"Check {e}: profiler's network share {share[e]['networks'] * 100:.1f} %; timed in the profiled lap "
                f"{nets[e] / measured[e] * 100:.1f} %")
        if base:
            line += f"; timed in the benchmark {base['networks_s'][e] / base['total_s'][e] * 100:.1f} %"
        L.append(line + ".")
    (out / "layers.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
