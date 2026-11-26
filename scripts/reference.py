"""Reference side of the parity check: iApp's own LineOCR.read, in Python, on a folder of images.

Writes for each image <name>.json (text, lines, dropped, rotation, text_angle, time) and <name>.bgr (the pixels
cv2.imread decoded, so scripts/parity.ts reads exactly the same input). Needs numpy, opencv-python, pyclipper and
onnxruntime, and the model folder downloaded with its runtime/ (see README.md).

Usage: python scripts/reference.py <model folder> <image folder> <output folder> [runs] [--lap K --csv FILE]

With runs > 1 it is a benchmark: two warm-up reads of the first page, then every page read `runs` times. Each page's
"ms" is then the median time of LineOCR.read, and "model_ms" the median time spent inside the networks.

With --lap K --csv FILE it is one lap of scripts/bench_laps.py: warm-up reads for --warmup-s seconds (at least two),
then every page read once in the lap's order (the page list rotated by K - 1), one row per read appended to FILE.
"""

import importlib.util
import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import cv2

IMAGES = {".png", ".jpg", ".jpeg"}


def load_line_ocr(model_dir: Path):
    init = model_dir / "runtime" / "__init__.py"
    spec = importlib.util.spec_from_file_location("openthai_runtime", init, submodule_search_locations=[str(init.parent)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["openthai_runtime"] = module
    spec.loader.exec_module(module)
    from openthai_runtime.line_engine import LineOCR

    return LineOCR(str(model_dir))


LAP_FIELDS = ["engine", "lap", "order", "page", "ms", "model_ms", "sha1", "chars", "start", "end"]


def main(model_dir: Path, src: Path, out: Path, runs: int = 1, lap: int = 0, lap_csv: Path | None = None,
         warmup_s: float = 0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ocr = load_line_ocr(model_dir)
    # Time spent inside the networks: LineOCR runs every model through _run.
    model_time = [0.0]
    run = ocr._run

    def timed(model, x):
        t = time.perf_counter()
        try:
            return run(model, x)
        finally:
            model_time[0] += time.perf_counter() - t

    ocr._run = timed
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGES)
    if lap:
        return run_lap(ocr, model_time, paths, out, lap, lap_csv, warmup_s)
    if runs > 1 and paths:
        for _ in range(2):
            ocr.read(cv2.imread(str(paths[0]), cv2.IMREAD_COLOR))
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        (out / f"{path.stem}.bgr").write_bytes(img.tobytes())
        times, models = [], []
        for _ in range(runs):
            model_time[0] = 0.0
            start = time.perf_counter()
            r = ocr.read(img)
            times.append((time.perf_counter() - start) * 1000)
            models.append(model_time[0] * 1000)
        ms, model_ms = statistics.median(times), statistics.median(models)
        row = {
            "width": img.shape[1], "height": img.shape[0], "ms": round(ms, 1), "model_ms": round(model_ms, 1),
            "runs_ms": [round(t, 1) for t in times],
            **{k: r[k] for k in ("text", "lines", "dropped", "rotation", "text_angle")},
        }
        (out / f"{path.stem}.json").write_text(json.dumps(row, ensure_ascii=False, default=float), encoding="utf-8")
        print(f"{path.stem:<40} {ms / 1000:6.1f} s  {len(r['lines'])} lines  rotation {r['rotation']}", flush=True)


def run_lap(ocr, model_time: list, paths: list, out: Path, lap: int, lap_csv: Path, warmup_s: float) -> None:
    shift = (lap - 1) % len(paths)
    order = paths[shift:] + paths[:shift]
    images = {p: cv2.imread(str(p), cv2.IMREAD_COLOR) for p in order}
    for p, img in images.items():
        (out / f"{p.stem}.bgr").write_bytes(img.tobytes())
        meta = out / f"{p.stem}.json"
        if not meta.exists():
            meta.write_text(json.dumps({"width": img.shape[1], "height": img.shape[0]}), encoding="utf-8")
    # Warm-up until the CPU is in the state the timed reads will see (a laptop clocks down under sustained load).
    begin, warm = time.perf_counter(), 0
    while warm < 2 or time.perf_counter() - begin < warmup_s:
        ocr.read(images[order[warm % len(order)]])
        warm += 1
    new = not lap_csv.exists()
    with lap_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LAP_FIELDS)
        if new:
            writer.writeheader()
        for position, p in enumerate(order, start=1):
            model_time[0] = 0.0
            start = time.time()
            t = time.perf_counter()
            r = ocr.read(images[p])
            ms = (time.perf_counter() - t) * 1000
            writer.writerow({
                "engine": "python", "lap": lap, "order": position, "page": p.stem, "ms": round(ms, 2),
                "model_ms": round(model_time[0] * 1000, 2), "sha1": hashlib.sha1(r["text"].encode("utf-8")).hexdigest(),
                "chars": len(r["text"]), "start": round(start * 1000), "end": round(time.time() * 1000),
            })
            f.flush()
            print(f"python lap {lap:02d} {p.stem:<34} {ms / 1000:6.2f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=int, nargs="?", default=1)
    ap.add_argument("--lap", type=int, default=0)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--warmup-s", type=float, default=0)
    a = ap.parse_args()
    main(a.model_dir, a.src, a.out, a.runs, a.lap, a.csv, a.warmup_s)
