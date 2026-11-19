# Vendored files

The dashboard ships one third-party library. It is copied byte for byte, never fetched at run time, and served from
the binary like every other asset.

| File | Library | Version | Licence | Bytes | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `uPlot.iife.min.js` | uPlot | 1.6.32 | MIT | 51,081 | `19c8d4c6ad88929a79f4ae49d6f7161566dfd0ba3d15cc495e974f787eb78f1f` |
| `uPlot.min.css` | uPlot | 1.6.32 | MIT | 1,857 | `df630c6a8d6f8eeaff264b50f73ce5b114f646ffd9a0bb74f049b0a00135fa04` |

- Source: the `dist/` folder of the `uplot` package, version 1.6.32 (project page https://github.com/leeoniya/uPlot).
  The minified file's first line names the version.
- What it draws: the curve panels (`parts/curve.js`). The score bar, matrix cells, strips, sparklines and the lineage
  drawing are hand-written SVG.
- No dependencies. It is loaded as a classic script and read as `globalThis.uPlot`.
- To update it: replace both files with the new release's `dist/uPlot.iife.min.js` and `dist/uPlot.min.css`, and
  write their sizes and `shasum -a 256` here.

## Licence

The MIT License (MIT)

Copyright (c) 2025, Leon Sorokin

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
