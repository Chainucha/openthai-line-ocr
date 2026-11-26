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
```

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

The same 24 pages read by iApp's Python `LineOCR.read` and by this package, on the same decoded pixels. Both give
identical text on all 24 pages, so they are equally accurate; the difference is time.

On this machine the package takes **about 2.2 times as long as Python** (median per page 2.26×, range 1.6–3.3×):
143 s for all 24 pages against 64 s.

| Page | Size | Python s | TS s | TS / Python | Networks s (Py / TS) | Everything else s (Py / TS) | Same text |
|---|---|---|---|---|---|---|---|
| damage-blur | 1240x760 | 1.33 | 2.81 | 2.11x | 1.23 / 2.19 | 0.10 / 0.62 | yes |
| damage-faded | 1240x760 | 1.40 | 3.05 | 2.18x | 1.26 / 2.46 | 0.14 / 0.59 | yes |
| damage-jpeg10 | 1240x760 | 1.27 | 3.06 | 2.41x | 1.14 / 2.46 | 0.13 / 0.60 | yes |
| damage-lowres | 413x253 | 1.43 | 2.86 | 2.00x | 1.32 / 2.38 | 0.11 / 0.47 | yes |
| damage-original | 1240x760 | 1.30 | 3.09 | 2.39x | 1.17 / 2.53 | 0.13 / 0.56 | yes |
| damage-photo | 1240x760 | 1.33 | 3.01 | 2.26x | 1.20 / 2.47 | 0.13 / 0.54 | yes |
| damage-rot180 (upside down) | 1240x760 | 3.45 | 7.84 | 2.27x | 3.19 / 6.63 | 0.26 / 1.22 | yes |
| damage-rot90 (sideways) | 760x1240 | 3.02 | 7.47 | 2.47x | 2.76 / 6.20 | 0.26 / 1.27 | yes |
| damage-skew5 (tilted 5°) | 1240x760 | 2.20 | 7.26 | 3.29x | 1.96 / 4.59 | 0.25 / 2.67 | yes |
| synthetic form | 1240x1329 | 2.07 | 5.05 | 2.44x | 1.88 / 4.09 | 0.20 / 0.96 | yes |
| synthetic ID card | 1012x638 | 1.75 | 3.25 | 1.86x | 1.63 / 2.73 | 0.12 / 0.52 | yes |
| synthetic invoice (Thai) | 1240x1325 | 2.81 | 5.11 | 1.82x | 2.51 / 4.21 | 0.30 / 0.90 | yes |
| synthetic invoice (English) | 1240x1313 | 2.92 | 5.42 | 1.85x | 2.65 / 4.59 | 0.28 / 0.82 | yes |
| synthetic receipt | 576x656 | 1.56 | 2.91 | 1.87x | 1.40 / 2.28 | 0.16 / 0.63 | yes |
| 10 real documents (median) | 1086-1700 wide | 3.50 | 8.46 | 2.41x | 3.14 / 6.70 | 0.37 / 1.75 | yes |

Each time is the median of 5 reads of the page, from handing over the pixels to the finished result; decoding the
image and loading the models are not counted. "Networks" is the time inside ONNX Runtime (detector and both
recognizers), "everything else" the rest of the page logic.

Where the gap comes from, measured:

- **The networks: 115 s against 58 s, 2.0×.** This is 80 % of the package's time. Python runs ONNX Runtime's native
  CPU build; the package runs onnxruntime-web, the WebAssembly build a browser uses, which has 128-bit SIMD only.
  The networks and their inputs are the same.
- **Everything else: 28 s against 6 s, 4.5×.** The image steps here are plain TypeScript, one pixel at a time
  (cubic warps for every line crop, contour tracing), where Python calls OpenCV's vectorised C++. Profiled on the
  tilted page: the cubic warps take about 0.4 s per read and contour post-processing about 0.2 s.
- **Rotated and tilted pages cost more in both:** the page is detected again after it is turned or straightened, and
  an upside-down page is read twice.

How the numbers behave:

- **Busy CPU against a short burst.** This laptop CPU runs faster for its first 2 seconds or so of load, then drops.
  The benchmark keeps it busy, so both sides are measured in the slower state. The detector alone takes 0.22 s
  (Python) and 0.37 s (package) at first, then about 0.45 s and 1.1 s once the CPU has slowed; WebAssembly loses more.
  A single page read in an otherwise idle browser therefore takes less than this table says: 0.8–3.8 s for these
  pages in Chrome.
- **Noise.** Over the 5 reads of a page, the slowest and fastest differ by a median of 9 % (Python) and 11 %
  (package), and by up to 80 % and 48 %. Read single pages as ±10 %, and the worst rows as rougher: the tilted page
  took 2.9 s, not 7.3 s, when measured again on its own.

Setup: Intel Core i7-12700H laptop (6 performance and 8 efficiency cores), 16 GB, Windows 11, on mains power, Balanced
power plan. One thread on each side: Python with `LineOCR(threads=1)` (onnxruntime 1.32.0, opencv-python-headless
5.1.0, numpy 2.5), the package in Node 24.22 with onnxruntime-web 1.31.1 and `numThreads = 1`, as in a browser page
without cross-origin isolation. Two warm-up reads before timing. Measured 2026-11-26.

To run it yourself, add a run count to the parity commands below:

```bash
python scripts/reference.py models/openthai-text <image folder> <output folder> 5
npm run parity -- <output folder> models/openthai-text --runs=5
```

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
