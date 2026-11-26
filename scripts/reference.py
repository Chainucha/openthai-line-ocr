"""Reference side of the parity check: iApp's own LineOCR.read, in Python, on a folder of images.

Writes for each image <name>.json (text, lines, dropped, rotation, text_angle, time) and <name>.bgr (the pixels
cv2.imread decoded, so scripts/parity.ts reads exactly the same input). Needs numpy, opencv-python, pyclipper and
onnxruntime, and the model folder downloaded with its runtime/ (see README.md).

Usage: python scripts/reference.py <model folder> <image folder> <output folder> [runs]

With runs > 1 it is a benchmark: two warm-up reads of the first page, then every page read `runs` times. Each page's
"ms" is then the median time of LineOCR.read, and "model_ms" the median time spent inside the networks.
"""

import importlib.util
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


def main(model_dir: Path, src: Path, out: Path, runs: int = 1) -> None:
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


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1)
