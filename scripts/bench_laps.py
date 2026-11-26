"""Timed laps of both engines, for a fair speed comparison: python scripts/bench_laps.py --help.

Each lap reads every page once with iApp's Python LineOCR (scripts/reference.py) and once with this package
(scripts/parity.ts), each in a fresh process that first reads pages untimed for --warmup-s seconds: a laptop CPU
clocks down a few seconds into sustained load, so without it a slower engine would be timed at a lower clock. The engine that goes first alternates
from lap to lap, so drift (heat, a CPU clocking down) does not favour either, and the page order rotates each lap.
Every read is one row of <out>/laps.csv: engine, lap, order, page, ms, time inside the networks, the output's SHA-1,
and start and end times. On Windows, typeperf samples the CPU's effective clock once a second into <out>/clock.csv.
Re-running resumes: a lap already complete for an engine is skipped. Then run scripts/bench_report.py <out>.
"""

import argparse
import csv
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNTERS = [r"\Processor Information(_Total)\% Processor Performance", r"\Processor(_Total)\% Processor Time"]

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("model_dir", type=Path)
ap.add_argument("images", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--laps", type=int, default=10)
ap.add_argument("--warmup-s", type=float, default=20)
ap.add_argument("--python", default=sys.executable, help="command that runs Python with numpy, cv2, pyclipper and onnxruntime")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
laps_csv = a.out / "laps.csv"

n_pages = sum(1 for p in a.images.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
done: dict[tuple[str, int], int] = {}
if laps_csv.exists():
    with laps_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            done[(r["engine"], int(r["lap"]))] = done.get((r["engine"], int(r["lap"])), 0) + 1

monitor = None
if sys.platform == "win32":
    monitor = subprocess.Popen(["typeperf", *COUNTERS, "-si", "1", "-o", str(a.out / "clock.csv"), "-f", "CSV", "-y"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
python = shlex.split(a.python, posix=False)
commands = {
    "python": lambda lap: [*python, str(HERE / "reference.py"), str(a.model_dir), str(a.images), str(a.out),
                           "--lap", str(lap), "--csv", str(laps_csv), "--warmup-s", str(a.warmup_s)],
    "ts": lambda lap: ["node", "--import", "tsx", str(HERE / "parity.ts"), str(a.out), str(a.model_dir),
                       f"--lap={lap}", f"--csv={laps_csv}", f"--warmup-s={a.warmup_s}"],
}
try:
    for lap in range(1, a.laps + 1):
        # Lap 1 starts with Python, which also writes the decoded pixels the TypeScript side reads.
        for engine in (["python", "ts"] if lap % 2 else ["ts", "python"]):
            if done.get((engine, lap), 0) >= n_pages:
                continue
            if done.get((engine, lap)):
                sys.exit(f"{engine} lap {lap} is half written in {laps_csv}: remove its rows and run again")
            subprocess.run(commands[engine](lap), check=True, cwd=HERE.parent)
finally:
    if monitor:
        monitor.terminate()
