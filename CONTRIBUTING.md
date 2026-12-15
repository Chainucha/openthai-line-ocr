# Contributing

Bug reports and pull requests are welcome.

## The rule: same output as the Python engine

This package is a step-for-step port of iApp's `LineOCR.read`. A change is correct when the text matches the Python
engine on every test page and line boxes agree within 2 px. Improvements that change the output belong upstream,
or behind an option that is off by default.

## Reporting a bug

Open an issue with:

- the page, **synthetic or redacted**: never attach a real document with personal data
- what the Python engine returns, and what this package returns
- browser or Node version, ONNX Runtime package and version, and execution provider

## Pull requests

1. Fork, then branch from `main`.
2. `npm ci`, then make the change.
3. `npm run typecheck` and `npm test` must pass. CI runs both, plus `npm run build`.
4. For a change to an image step, regenerate or extend the fixtures with `scripts/reference.py` so the test compares
   against OpenCV's own output.
5. For a change to the engine, run `npm run parity` against the Python engine and give the result in the pull
   request.

## License

By contributing you agree that your contribution is licensed under the Apache License 2.0.
