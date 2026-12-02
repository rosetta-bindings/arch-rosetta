# Superposition in the browser (arch wasm + React + vtk.js)

The browser version of [`../superposition`](../superposition): the same two phases, in one page.

1. **Build:** faults (generated with an elliptical or rectangular tipline and an optional
   curvature, or loaded from Gocad TSurf / OBJ / STL / PLY / VTP), per-fault BCs, material,
   half-space, the loadings to superpose and the observation grids. *Compute* runs the
   **n basis simulations** with the rosetta-generated `arch` WebAssembly module.
2. **Explore:** the remote orientation, the stress ratio, the magnitudes, the fault pressures
   and the thermal field. Every change is a weighted sum of the stored bases. That takes a
   few tens of milliseconds and needs no solve.

Projects use the `.npz` format of `core.py` and work both ways. *Open project* reads a file
written by `builder.py` / `core.py compute`, and *Save project* writes a file that
`viewer.py` opens. Definitions (`.spec.json`) and viewer parameters (`params.json`) are also
shared. You can drag and drop any of these files onto the page.

## Run

```bash
# 1. build the wasm module (stock emsdk activated in the shell)
cd bindings/wasm && emcmake cmake -S . -B build && cmake --build build && cd ../..

# 2. serve the REPOSITORY ROOT (the page loads ../../bindings/wasm/build/arch.js
#    and ../superposition/demo.npz) and open the page
python3 -m http.server 8000
open http://localhost:8000/examples/superposition-web/
```

`?arch=<url of arch.js>` loads the module from elsewhere (the `.wasm` file must sit next to it).
React, htm and vtk.js come from CDNs (esm.sh, unpkg), so there is no build step.

## Compute in the browser

The wasm build has no threads. The page therefore cuts the work into *(basis, chunk of
observation points)* units and runs them on a pool of Web Workers (*Solver > Workers*, one per
logical core by default). Each worker has its own `arch` instance and model. A worker keeps the
basis it last solved, so its next chunk of that basis only costs post-processing. In
`core.py`, each basis is solved once and the grids are post-processed with
`ParallelPostprocess` instead.

The cost is mostly the post-processing of the grids in a half-space: about 3.4 ms per point
per basis on one core (Apple Silicon). The demo model (9 bases, 21k points) takes about
11 min on one core and much less with a pool of workers. Coarser grids are the easiest way to
iterate faster.

The results equal those of the Python binding: on `demo.npz`, the relative difference is about
1e-10 for the Burgers vectors and the grid stresses.

## Files

| file | role |
|---|---|
| `index.html` | page shell, CSS, CDN imports |
| `app.js` | React UI (htm, no JSX/build): builder tabs, explorer, files, colour bars |
| `scene.js` | vtk.js: faults, planes (colour bands + iso-lines), volume rendering and iso-surfaces, axes, camera |
| `core.js` | port of `core.py`: geometry, bases, `createSession` (the arch model of a spec), α(params), superposition, derived fields. Plain script: page, worker and node |
| `compute.js` | worker pool / scheduler |
| `worker.js` | one arch wasm instance per worker |
| `npz.js` | NumPy `.npz` reader (zip64, deflate) and writer |

Headless check from node (single thread, about 11 min for the demo):

```js
const C = require("./core.js");
require("../../bindings/wasm/build/arch.js")().then((M) => {
    const prj = C.compute(M, C.demoSpec(), (k, n, msg) => console.log(k, "/", n, msg));
});
```
