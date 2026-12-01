// openthai-line-ocr: OpenThai2.1-OCR-Text's LineOCR in TypeScript, and the OpenCV image steps it runs on.

// The engine.
export {
  type DroppedLine, type PageLine, type PageResult, type PageTiming, type ReadOptions, type RgbaImage, type WithUpright, readPage,
} from "./ocr.js";
export { MODEL_URL, type ModelFiles, type OrtModule, fetchModelFiles, loadModels } from "./models.js";
export type { Char, ModelName, Models, Reading, RunModel } from "./types.js";
export type { Word } from "./words.js";
export { CFG, type Config } from "./config.js";

// Image preprocessing, bit for bit as opencv-python 5.1 and pyclipper 1.4 do it.
export {
  type Mat3, type Point, type Quad, type Raster,
  applyMat, flatten, invert3, multiply3, padWhite, perspectiveTransform, resizeLinear, rgbaToBgr, rot90, toGray,
  warpAffine, warpQuad,
} from "./image.js";
export {
  type RotatedRect, arcLength, boxPoints, contourArea, convexHull, findContours, minAreaRect, offsetPolygon,
} from "./contours.js";
export { deskew, rot90Matrix } from "./orient.js";
export { detect } from "./detect.js";
export { cropLine, recognize } from "./recognize.js";
export { readingOrder } from "./columns.js";
export { canonical, clean, dropReason, lineText } from "./text.js";
