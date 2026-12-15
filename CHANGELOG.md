# Changelog

All notable changes to this package. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the package uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-15

First release. A port of OpenThai2.1-OCR-Text-20261118's `LineOCR.read` (iApp, commit c765cb8).

### Added

- `readPage`: page orientation and deskew, text-line detection, recognition with the second recognizer, column-aware
  reading order, floating tone marks, the line filter, and word boxes, all mapped back to the image as given.
- `keepImage` option: the upright image and the page-to-upright matrix, for layout work after the OCR.
- OpenCV-exact image steps exported on their own (`resizeLinear`, `warpQuad`, `warpAffine`, `findContours`,
  `minAreaRect`, `offsetPolygon` and others).
- Upside-down pages caught even when they read with fair confidence.

[Unreleased]: https://github.com/Chainucha/openthai-line-ocr/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Chainucha/openthai-line-ocr/releases/tag/v0.1.0
