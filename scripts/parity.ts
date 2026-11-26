// Parity check against iApp's Python LineOCR. Reads the folder scripts/reference.py wrote (<name>.bgr pixels and
// <name>.json), runs readPage in Node on the same pixels with onnxruntime-web (WebAssembly, the browser's numerics),
// and reports per page: text identical, CER between the two texts, the worst line box offset, and both times.
// This side's output goes to <folder>/ts/<name>.json.
//
// With --runs=N (N > 1) it is a benchmark: two warm-up reads of the first page, then every page read N times, each
// time the median; "model" is the median time inside the networks. Run reference.py with the same N to compare.
//
// Usage: npm run parity -- <folder> <model folder> [--runs=N] [page name ...]

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import * as ort from "onnxruntime-web/wasm";
import { loadModels, readPage } from "../src/index.js";

type Box = number[][];
type Ref = {
  width: number; height: number; ms: number; model_ms?: number; text: string; lines: { box: Box }[]; rotation: number;
};

const args = process.argv.slice(2);
const runs = Number(args.find((a) => a.startsWith("--runs="))?.slice(7) ?? 1);
const [folder, modelDir, ...only] = args.filter((a) => !a.startsWith("--"));
const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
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
  const loaded = await loadModels(ort, {
    det: file("det.onnx"), rec: file("rec.onnx"), rec2: file("rec2.onnx"), dict: readFileSync(join(modelDir, "rec_dict.txt"), "utf8"),
  }, { executionProviders: ["wasm"] });
  let modelMs = 0;
  const models = {
    ...loaded,
    run: async (...a: Parameters<typeof loaded.run>) => {
      const t = performance.now();
      try {
        return await loaded.run(...a);
      } finally {
        modelMs += performance.now() - t;
      }
    },
  };
  const names = readdirSync(folder).filter((f) => f.endsWith(".bgr")).map((f) => f.slice(0, -4))
    .filter((n) => !only.length || only.includes(n)).sort();
  mkdirSync(join(folder, "ts"), { recursive: true });
  const rows: string[][] = [];
  let identical = 0;
  const pixels = (ref: Ref, name: string) => {
    const bgr = readFileSync(join(folder, `${name}.bgr`));
    const data = new Uint8ClampedArray(ref.width * ref.height * 4);
    for (let i = 0; i < ref.width * ref.height; i++) data.set([bgr[i * 3 + 2], bgr[i * 3 + 1], bgr[i * 3], 255], i * 4);
    return { data, width: ref.width, height: ref.height };
  };
  if (runs > 1 && names.length) {
    const first: Ref = JSON.parse(readFileSync(join(folder, `${names[0]}.json`), "utf8"));
    for (let i = 0; i < 2; i++) await readPage(pixels(first, names[0]), models);
  }
  for (const name of names) {
    const ref: Ref = JSON.parse(readFileSync(join(folder, `${name}.json`), "utf8"));
    const image = pixels(ref, name);
    const times: number[] = [], inModels: number[] = [];
    let page!: Awaited<ReturnType<typeof readPage>>;
    for (let i = 0; i < runs; i++) {
      modelMs = 0;
      const start = performance.now();
      page = await readPage(image, models);
      times.push(performance.now() - start);
      inModels.push(modelMs);
    }
    const ms = median(times), model = median(inModels);
    writeFileSync(join(folder, "ts", `${name}.json`), JSON.stringify({ ...page, ms, model_ms: model, runs_ms: times }, null, 1));
    const same = page.text === ref.text;
    identical += Number(same);
    rows.push([
      name, same ? "yes" : "no", `${(cer(ref.text, page.text) * 100).toFixed(2)}%`,
      worstBox(ref.lines.map((l) => l.box), page.lines.map((l) => l.box)).toFixed(1),
      `${ref.lines.length}/${page.lines.length}`, `${ref.rotation}/${page.rotation}`,
      (ref.ms / 1000).toFixed(2), (ms / 1000).toFixed(2),
      ref.model_ms === undefined ? "-" : (ref.model_ms / 1000).toFixed(2), (model / 1000).toFixed(2),
    ]);
    console.log(rows[rows.length - 1].join("\t"));
  }
  const head = ["page", "same text", "CER", "worst box px", "lines py/ts", "rotation py/ts", "py s", "ts s", "py model s", "ts model s"];
  const table = [head, head.map(() => "---"), ...rows].map((r) => `| ${r.join(" | ")} |`).join("\n");
  writeFileSync(join(folder, "report.md"), `${table}\n\nIdentical text: ${identical} of ${names.length}\n`);
  console.log(`\n${table}\n\nIdentical text: ${identical} of ${names.length}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
