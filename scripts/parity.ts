// Parity check against iApp's Python LineOCR. Reads the folder scripts/reference.py wrote (<name>.bgr pixels and
// <name>.json), runs readPage in Node on the same pixels with onnxruntime-web (WebAssembly, the browser's numerics),
// and reports per page: text identical, CER between the two texts, the worst line box offset, and both times.
// This side's output goes to <folder>/ts/<name>.json.
//
// Usage: npm run parity -- <folder> <model folder> [page name ...]

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import * as ort from "onnxruntime-web/wasm";
import { loadModels, readPage } from "../src/index.js";

type Box = number[][];
type Ref = { width: number; height: number; ms: number; text: string; lines: { box: Box }[]; rotation: number };

const [folder, modelDir, ...only] = process.argv.slice(2);
if (!folder || !modelDir) throw new Error("usage: npm run parity -- <folder> <model folder> [page name ...]");

/** Character error rate with whitespace removed: the two sides may differ only in spaces. */
function cer(ref: string, hyp: string): number {
  const a = [...ref.normalize("NFC").replace(/\s+/g, "")], b = [...hyp.normalize("NFC").replace(/\s+/g, "")];
  if (!a.length) return b.length ? 1 : 0;
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    prev = cur;
  }
  return prev[b.length] / a.length;
}

const boxGap = (a: Box, b: Box) => Math.max(...a.map((p, i) => Math.hypot(p[0] - b[i][0], p[1] - b[i][1])));

/** Worst offset over every line of either side, each matched to the closest box on the other side. */
function worstBox(a: Box[], b: Box[]): number {
  if (!a.length || !b.length) return a.length || b.length ? Infinity : 0;
  const one = (from: Box[], to: Box[]) => Math.max(...from.map((x) => Math.min(...to.map((y) => boxGap(x, y)))));
  return Math.max(one(a, b), one(b, a));
}

async function main() {
  ort.env.wasm.numThreads = 1;
  const file = (name: string) => new Uint8Array(readFileSync(join(modelDir, name)));
  const models = await loadModels(ort, {
    det: file("det.onnx"), rec: file("rec.onnx"), rec2: file("rec2.onnx"), dict: readFileSync(join(modelDir, "rec_dict.txt"), "utf8"),
  }, { executionProviders: ["wasm"] });
  const names = readdirSync(folder).filter((f) => f.endsWith(".bgr")).map((f) => f.slice(0, -4))
    .filter((n) => !only.length || only.includes(n)).sort();
  mkdirSync(join(folder, "ts"), { recursive: true });
  const rows: string[][] = [];
  let identical = 0;
  for (const name of names) {
    const ref: Ref = JSON.parse(readFileSync(join(folder, `${name}.json`), "utf8"));
    const bgr = readFileSync(join(folder, `${name}.bgr`));
    const data = new Uint8ClampedArray(ref.width * ref.height * 4);
    for (let i = 0; i < ref.width * ref.height; i++) data.set([bgr[i * 3 + 2], bgr[i * 3 + 1], bgr[i * 3], 255], i * 4);
    const start = performance.now();
    const page = await readPage({ data, width: ref.width, height: ref.height }, models);
    const ms = performance.now() - start;
    writeFileSync(join(folder, "ts", `${name}.json`), JSON.stringify({ ...page, ms }, null, 1));
    const same = page.text === ref.text;
    identical += Number(same);
    rows.push([
      name, same ? "yes" : "no", `${(cer(ref.text, page.text) * 100).toFixed(2)}%`,
      worstBox(ref.lines.map((l) => l.box), page.lines.map((l) => l.box)).toFixed(1),
      `${ref.lines.length}/${page.lines.length}`, `${ref.rotation}/${page.rotation}`,
      (ref.ms / 1000).toFixed(1), (ms / 1000).toFixed(1),
    ]);
    console.log(rows[rows.length - 1].join("\t"));
  }
  const head = ["page", "same text", "CER", "worst box px", "lines py/ts", "rotation py/ts", "py s", "ts s"];
  const table = [head, head.map(() => "---"), ...rows].map((r) => `| ${r.join(" | ")} |`).join("\n");
  writeFileSync(join(folder, "report.md"), `${table}\n\nIdentical text: ${identical} of ${names.length}\n`);
  console.log(`\n${table}\n\nIdentical text: ${identical} of ${names.length}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
