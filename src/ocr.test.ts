import { describe, expect, it } from "vitest";
import { readPage } from "./ocr.js";
import type { Models } from "./types.js";

// Stand-in networks: the detector finds nothing, so the page is read as given with no lines.
const blank: Models = {
  chars: [],
  rec2: false,
  run: async (_model, _input, dims) => ({ data: new Float32Array(dims[2] * dims[3]), dims: [1, 1, dims[2], dims[3]] }),
};

function rgba(width: number, height: number) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) data.set([i % 251, (i * 7) % 253, (i * 13) % 255, 255], i * 4);
  return { data, width, height };
}

describe("readPage upright image", () => {
  it("maps a page read as given with the identity and returns its pixels as BGR", async () => {
    const page = rgba(400, 300);
    const res = await readPage(page, blank, { keepImage: true });
    expect(res.toUpright).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    expect([res.upright.width, res.upright.height, res.upright.channels]).toEqual([400, 300, 3]);
    for (const i of [0, 1, 12345, 400 * 300 - 1]) {
      expect([...res.upright.data.subarray(i * 3, i * 3 + 3)]).toEqual([page.data[i * 4 + 2], page.data[i * 4 + 1], page.data[i * 4]]);
    }
  });

  it("leaves the image out unless asked", async () => {
    const res = await readPage(rgba(400, 300), blank);
    expect("upright" in res).toBe(false);
    expect(res.toUpright).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  });
});
