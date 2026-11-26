// Loading OpenThai2.1-OCR-Text's networks into ONNX Runtime. The runtime is passed in (onnxruntime-web in a browser or
// Node, onnxruntime-node in Node), so this package fixes neither its build nor how its WebAssembly files are served.

import type { ModelName, Models } from "./types.js";

/** The Hugging Face commit the port was checked against. Other commits may change the networks or the runtime. */
export const MODEL_URL =
  "https://huggingface.co/iapp/OpenThai2.1-OCR-Text-20261118/resolve/c765cb8017c406ddc2a518de51db22bb2e2bbd07";

/** The parts of an ONNX Runtime module this package uses (onnxruntime-web and onnxruntime-node both fit). */
export type OrtModule = {
  InferenceSession: { create(model: Uint8Array, options?: object): Promise<OrtSession> };
  Tensor: new (type: "float32", data: Float32Array, dims: readonly number[]) => unknown;
};
type OrtSession = {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: unknown; dims: readonly number[] }>>;
};

/** The model files: det.onnx, rec.onnx, rec2.onnx (optional) and rec_dict.txt. */
export type ModelFiles = { det: Uint8Array; rec: Uint8Array; rec2?: Uint8Array; dict: string };

/** Fetches the model files from a folder URL that serves them, MODEL_URL by default. */
export async function fetchModelFiles(baseUrl = MODEL_URL, fetchFn: typeof fetch = fetch): Promise<ModelFiles> {
  const get = async (path: string) => {
    const res = await fetchFn(`${baseUrl}/${path}`);
    if (!res.ok) throw new Error(`${path}: HTTP ${res.status} from ${baseUrl}`);
    return res;
  };
  const bytes = async (path: string) => new Uint8Array(await (await get(path)).arrayBuffer());
  const [det, rec, rec2, dict] = await Promise.all([
    bytes("det.onnx"), bytes("rec.onnx"), bytes("rec2.onnx"), get("rec_dict.txt").then((r) => r.text()),
  ]);
  return { det, rec, rec2, dict };
}

/**
 * ONNX sessions for the model files, wrapped as the `Models` readPage takes. `options` go to
 * InferenceSession.create, e.g. { executionProviders: ["wasm"] }.
 */
export async function loadModels(ort: OrtModule, files: ModelFiles, options?: object): Promise<Models> {
  const [det, rec, rec2] = await Promise.all([
    ort.InferenceSession.create(files.det, options),
    ort.InferenceSession.create(files.rec, options),
    files.rec2 ? ort.InferenceSession.create(files.rec2, options) : null,
  ]);
  const sessions: Record<ModelName, OrtSession | null> = { det, rec, rec2 };
  return {
    // CTC classes: 0 is the blank, then the dictionary, then the space PaddleOCR appends.
    chars: ["", ...files.dict.split("\n").filter(Boolean), " "],
    rec2: rec2 !== null,
    run: async (model, input, dims) => {
      const s = sessions[model];
      if (!s) throw new Error(`model ${model} is not loaded`);
      const out = (await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", input, dims) }))[s.outputNames[0]];
      return { data: out.data as Float32Array, dims: out.dims };
    },
  };
}
