# openthai-line-ocr

Thai OCR in TypeScript: [OpenThai2.1-OCR-Text](https://huggingface.co/iapp/OpenThai2.1-OCR-Text-20261118)'s line
engine, `LineOCR.read` from iApp's `runtime/line_engine.py`, ported step for step. It runs wherever ONNX Runtime runs:
a browser page, a Web Worker, or Node. The image never has to leave the device.

It does every step the Python engine does, with the same settings and in the same order:

- page orientation (sideways and upside down) and deskew, detected from the text itself
- text-line detection (DB post-processing), and lines cut at wide blank gaps
- recognition, with the second recognizer for loopless Thai fonts
- column-aware reading order (prose columns, tables, lists, titles across columns)
- floating tone marks put back into their lines, and the line filter (dropped lines come back with a reason)
- word boxes, and every box mapped back to the image as given

The image steps match opencv-python 5.1 and pyclipper bit for bit, so a page reads the same as in Python. On a
24-page test set (synthetic invoices, damaged copies, real documents) the text was identical on every page. Line
boxes agreed within 2 px; the only differences come from float rounding in the detector network between ONNX
Runtime's WebAssembly and CPU builds.

Not ported: the Python engine's process pool, its VLM fallback (`HybridEngine`), and the OpenVINO backend.

## Use

```bash
npm install github:Chainucha/openthai-line-ocr onnxruntime-web
```

```ts
import * as ort from "onnxruntime-web/wasm";
import { fetchModelFiles, loadModels, readPage } from "openthai-line-ocr";

// About 7 MB from Hugging Face, pinned to the commit the port was checked against (MODEL_URL).
const models = await loadModels(ort, await fetchModelFiles(), { executionProviders: ["wasm"] });

const ctx = canvas.getContext("2d")!;
const page = await readPage(ctx.getImageData(0, 0, canvas.width, canvas.height), models);
page.text; // the page's text, one row per line
page.lines; // { text, confidence, row, box, words }[], boxes in the image's own pixels
page.dropped; // lines the filter dropped, each with its reason
page.rotation; // 0, 90, 180 or 270: how far the page was turned to read it
page.toUpright; // 3x3 matrix from the image's pixels to the upright image the lines were read on
```

To work on the page after the OCR (tables, layout), ask for the upright image too:
`readPage(image, models, { keepImage: true })` adds `upright`, a BGR `Raster` that has been turned and deskewed the
way the OCR read it. `applyMat(page.toUpright, box)` moves a line or word box onto it. The image is left out by
default, because a page held in memory costs width × height × 3 bytes.

`readPage` takes any `{ data, width, height }` with 4 bytes (RGBA) per pixel, so `ImageData` works as it is. In
Node, decode the image with any library that gives RGBA pixels, and pass `onnxruntime-web` or `onnxruntime-node`.
To serve the models yourself, pass a folder URL to `fetchModelFiles(url)`, or build the `ModelFiles` from bytes you
already have. Run it in a Web Worker to keep a page responsive: a page takes about 1 to 4 seconds on one thread.

### Image preprocessing

The OpenCV steps are exported for use on their own, on interleaved 8-bit pixels (`Raster`, BGR or grey):

| Function | OpenCV / Python equivalent |
|---|---|
| `resizeLinear` | `cv2.resize(img, size)` (INTER_LINEAR) |
| `warpQuad` | `cv2.warpPerspective` of a quad to a rectangle (INTER_CUBIC, BORDER_REPLICATE) |
| `warpAffine` | `cv2.warpAffine` (INTER_CUBIC, BORDER_CONSTANT) |
| `toGray`, `rgbaToBgr` | `cv2.cvtColor` BGR2GRAY, RGBA to BGR |
| `rot90`, `padWhite` | `np.rot90`, `cv2.copyMakeBorder` with white |
| `deskew`, `rot90Matrix` | iApp's `_deskew` and `_rot90_matrix` |
| `flatten` | iApp's `_flatten`: dark text on white from any line crop |
| `findContours` | `cv2.findContours(RETR_LIST, CHAIN_APPROX_SIMPLE)` |
| `convexHull`, `minAreaRect`, `boxPoints` | the OpenCV functions of the same name |
| `contourArea`, `arcLength` | the OpenCV functions of the same name |
| `offsetPolygon` | pyclipper's round offset (`JT_ROUND`, `ET_CLOSEDPOLYGON`) |

The engine's own steps are exported too (`detect`, `recognize`, `readingOrder`, `canonical`, `dropReason`), and
`CFG` holds the settings, each with where its value comes from.

## Speed against the Python engine

The package takes **2.11 times as long as iApp's Python engine** (95 % interval 2.08–2.15), on every one of 24 test
pages (1.98× to 2.41× per page). Both give identical text on every page in every lap, so they are equally accurate;
the difference is time. 80 % of the package's time is the neural networks, which run 1.8× slower in WebAssembly
than in native ONNX Runtime. The image preprocessing is 3.5× slower, but it is a small part of the total.

### Time by layer

Seconds for all 24 pages:

| Layer | Python | TS | TS ÷ Python | Python share | TS share |
|---|--:|--:|--:|--:|--:|
| Networks | 49.9 s | 92.2 s | 1.8× | 90.4 % | 79.0 % |
| Preprocessing | 4.1 s | 14.3 s | 3.5× | 7.5 % | 12.2 % |
| Postprocessing | 0.5 s | 6.3 s | 13× | 0.9 % | 5.4 % |
| Page logic | 0.7 s | 0.3 s | 0.4× | 1.2 % | 0.3 % |
| Runtime | 0.0 s | 3.7 s | – | 0 % | 3.1 % |
| **Total** | **55.2 s** | **116.7 s** | **2.1×** | 100 % | 100 % |

What each layer covers:

- **Networks** (the engine): ONNX Runtime running det.onnx, rec.onnx and rec2.onnx.
- **Preprocessing**: pixels made ready for the networks. Colour conversion, padding, scaling and normalising for the
  detector; line crops (perspective warp), turns, grey + flatten, scaling and batching for the recognizer; deskew.
- **Postprocessing**: network output made into results. Box extraction (threshold, contours, rectangles, offset,
  box score) and CTC decoding.
- **Page logic**: orientation and deskew decisions, line splitting, reading order, marks, the filter, words, text
  clean-up.
- **Runtime**: garbage collection and glue outside the engine.

Why each layer differs:

- **Networks:** the same models on the same inputs. Python runs ONNX Runtime's native CPU build (AVX2); the package
  runs onnxruntime-web, the WebAssembly build a browser uses (128-bit SIMD only).
- **Preprocessing and postprocessing:** Python calls OpenCV and pyclipper, vectorised C++. The package does the same
  steps in plain TypeScript, one pixel or one point at a time, to match OpenCV bit for bit. The cubic warps behind
  every line crop are the largest part.
- **Page logic:** the package is faster here. These are loops over boxes and characters, which JavaScript's JIT
  runs faster than CPython.

### Per page

Medians of the clean reads (see validation) over 10 laps. The interval is a 95 % bootstrap interval over the laps.

| Page | Python | TS | TS ÷ Python | 95 % CI |
|---|--:|--:|--:|--:|
| damage-blur | 1.13 s | 2.42 s | 2.13× | 2.02–2.24 |
| damage-faded | 1.17 s | 2.44 s | 2.09× | 2.03–2.17 |
| damage-jpeg10 | 1.13 s | 2.40 s | 2.12× | 1.97–2.20 |
| damage-lowres | 1.10 s | 2.24 s | 2.03× | 1.96–2.09 |
| damage-original | 1.16 s | 2.43 s | 2.10× | 2.00–2.22 |
| damage-photo | 1.13 s | 2.42 s | 2.14× | 1.98–2.21 |
| damage-rot180 (upside down) | 2.97 s | 6.03 s | 2.03× | 1.97–2.09 |
| damage-rot90 (sideways) | 2.59 s | 5.38 s | 2.08× | 2.00–2.17 |
| damage-skew5 (tilted 5°) | 1.95 s | 4.70 s | 2.41× | 2.29–2.50 |
| synthetic form | 1.92 s | 3.98 s | 2.07× | 1.99–2.15 |
| synthetic ID card | 1.49 s | 2.95 s | 1.98× | 1.88–2.05 |
| synthetic invoice (Thai) | 2.30 s | 4.83 s | 2.10× | 2.00–2.13 |
| synthetic invoice (English) | 2.48 s | 5.10 s | 2.06× | 1.98–2.12 |
| synthetic receipt | 1.36 s | 2.80 s | 2.05× | 2.02–2.15 |
| 10 real documents (median) | 3.21 s | 6.96 s | 2.14× | 2.03–2.24 ¹ |

¹ For the real documents, the range of the 10 pages' ratios.

The spread over laps (coefficient of variation) is 1.8–5.0 % for Python and 1.8–5.6 % for the package on these
pages; on the real documents the package's median is higher (12.7 %) because their reads were the ones most often
under outside load (see validation).

The tilted page costs the package most (2.41×): deskew rotates the whole page with a cubic warp in TypeScript, and
the page is detected again. Rotated pages are slower in both engines because the page is detected (and, upside down,
read) again after it is turned.

### Method

Both engines do the same job on the same machine under the same conditions, and the data is checked before any
number is reported.

- **Same input.** `scripts/reference.py` decodes each page once with `cv2.imread` and writes the pixels; the package
  reads those exact pixels. Decoding and model loading are not timed: each read runs from handing over the pixels to
  the finished result.
- **Same resources.** One thread each: Python with `LineOCR(threads=1)` (onnxruntime 1.32.0, opencv-python-headless
  5.1.0, numpy 2.5), the package in Node 24.22 with onnxruntime-web 1.31.1 and `numThreads = 1`, as in a browser
  page without cross-origin isolation.
- **Laps.** `scripts/bench_laps.py` runs 10 laps. Each lap reads all 24 pages with each engine, each engine in a fresh
  process. The engine that goes first alternates (ABBA), so slow drift favours neither, and the page order rotates by
  one each lap, so no page is always first.
- **Same CPU state.** A laptop CPU runs faster for its first few seconds under load, then clocks down (here to about
  75 % of its 1.8 GHz base). Each engine therefore reads pages untimed for 20 s before its timed reads, so both are
  timed in the sustained state. `typeperf` logs the CPU's effective clock (`% Processor Performance`) and total load
  once a second, and every read is matched to the samples taken during it.
- **Robust statistics.** Per page, the median over laps; per engine, the sum of page medians; overall, the geometric
  mean of the per-page ratios, with a 95 % bootstrap interval (laps resampled within each page, then pages resampled).
- **Layers.** `scripts/bench_layers.py` runs one more lap per engine under a sampling profiler: py-spy for Python
  (250 samples a second), V8's profiler for the package (every 1 ms), both started after the warm-up. Each sample goes
  to the first layer found walking its stack outwards from the innermost frame, using the same function boundaries on
  both sides (listed in the script). For Python, time inside OpenCV, NumPy or ONNX Runtime counts for the Python line
  that called it. The profiled lap gives each layer's **share**; the seconds above are that share times the
  benchmark's total.

### Validation

`scripts/bench_report.py` checks the data before it reports a number:

| # | Check | Result | Pass? |
|---|---|---|---|
| 1 | Every read present | 480 of 480 | ✅ |
| 2 | Same output in every lap | 24 of 24 pages | ✅ |
| 3 | Same output on both engines | 24 of 24 pages | ✅ |
| 4 | Same CPU clock for both engines | 75 % and 75 % | ✅ |
| 5 | No outside load | 89 reads set aside | ⚠️ ² |
| 6 | Outliers not explained by load | 8 of 480 (1.7 %) | ✅ |
| 7 | Stable over laps (median CV) | 3.3 % and 2.7 % | ✅ |
| 8 | Odd laps agree with even laps | 2.10× and 2.13× | ✅ |
| 9 | No drift over laps or within a lap | \|ρ\| ≤ 0.10 | ✅ |
| 10 | Layer split matches the timers | 90.4 / 90.2 %, 79.0 / 80.1 % | ✅ |

How each check is made:

- **1:** 2 engines × 24 pages × 10 laps.
- **2, 3:** the SHA-1 of each read's text.
- **4:** median effective clock during each engine's reads (`% Processor Performance`), at most 5 % apart.
- **5:** a read counts as loaded when the whole machine was above 15 % CPU during it (one busy thread of 20 is 5 %).
- **6:** robust z-score (median and MAD) above 3.5, per engine and page. 39 reads were flagged; 31 of them were
  under outside load. The limit is 2 % of reads.
- **7:** coefficient of variation of each page's reads, Python then package; limit 10 %.
- **8:** the overall ratio from odd laps and from even laps, at most 5 % apart.
- **9:** Spearman's ρ between time and lap number, and between time and position in the lap, with a permutation
  test; a warning needs |ρ| ≥ 0.2 and p < 0.01.
- **10:** the profiler's network share against the network time measured with timers: Python 90.4 % against
  90.2 %, package 79.0 % against 80.1 %.

² Something else loaded the machine during Python laps 7–9 and the package's lap 10. Those 89 reads are set aside,
and checks 6–10 and all results use the 391 clean reads. Over all 480 reads the result is 2.10× instead of 2.11×,
so the set-aside reads do not change the conclusion.

### What to keep in mind

- **The machine.** Intel Core i7-12700H laptop (6 performance and 8 efficiency cores), 16 GB, Windows 11, on mains
  power, Balanced power plan, measured 2026-11-26. Other machines will differ, the ratio less than the seconds.
- **Short bursts are faster.** One page read on an idle CPU finishes before the clock drops: the detector alone takes
  0.22 s (Python) and 0.37 s (package) at first, then about 0.45 s and 1.1 s. A single page in an idle browser tab
  therefore reads faster than this table says: 0.8–3.8 s for these pages in Chrome. The WebAssembly side loses more
  when the clock drops.
- **The profiler speeds the package up.** With V8's profiler sampling every 1 ms, the package's lap took 72 s
  instead of 117 s (sampling every 50 ms gives no speed-up). The 1 ms timer appears to keep Windows from clocking the
  CPU down; the exact mechanism was not confirmed. The shares do not move (networks 79.6 % profiled, 80.1 % not),
  which is why the layer seconds come from the shares and not from the profiled lap's times. py-spy slows Python by
  about 8 % and does not move its shares either.

### Run it

```bash
pip install numpy "opencv-python-headless==5.1.*" pyclipper onnxruntime huggingface_hub py-spy
python scripts/bench_laps.py models/openthai-text <image folder> <out> --laps 10   # about 40 minutes for 24 pages
python scripts/bench_report.py <out>                                               # validation, then <out>/report.md
python scripts/bench_layers.py models/openthai-text <image folder> <out>           # layer shares, <out>/layers/
```

`--python` names the interpreter that has those packages. On Windows, py-spy needs the interpreter itself, not a
launcher such as `uv run` or a uv venv's `python.exe`: pass the venv's base interpreter with `--python` and its
`site-packages` with `--pythonpath`. The clock log needs Windows (`typeperf`); elsewhere the clock checks are skipped.
Keep `<out>` out of git when the pages are real documents.

## Develop

```bash
npm install
npm run typecheck
npm test        # bit-exactness against OpenCV and pyclipper, and the engine's rules on synthetic layouts
npm run build   # dist/
```

The tests compare against `src/cv.fixtures.json` and `src/det.fixtures.json`: OpenCV's and pyclipper's output on
small random images and probability maps, made with opencv-python 5.1 and pyclipper 1.4.

### Parity with the Python engine

Check that a page reads the same as iApp's own Python code:

```bash
# The model with its runtime, at the pinned commit.
python -c "from huggingface_hub import snapshot_download as d; d('iapp/OpenThai2.1-OCR-Text-20261118', revision='c765cb8017c406ddc2a518de51db22bb2e2bbd07', local_dir='models/openthai-text')"
pip install numpy "opencv-python-headless==5.1.*" pyclipper onnxruntime huggingface_hub
python scripts/reference.py models/openthai-text <image folder> <output folder>
npm run parity -- <output folder> models/openthai-text
```

It reports per page whether the text is identical, the CER between the two texts, the worst box offset in pixels,
and both times. Keep the output folder out of git when the images are real documents.

## License

Apache License 2.0 (`LICENSE`). The package ports Apache-2.0 code from iApp Technology and OpenCV, and Clipper's
round offset under the Boost Software License 1.0 (`LICENSE-BOOST`). `NOTICE` lists each source.
