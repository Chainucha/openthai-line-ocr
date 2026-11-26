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
