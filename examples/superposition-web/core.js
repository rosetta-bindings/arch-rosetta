// =============================================================================
//  Superposition core (JavaScript port of ../superposition/core.py)
//
//  Plain script, no DOM and no vtk.js: it is loaded by the page (index.html),
//  by the compute worker (worker.js, importScripts) and by node (require), and
//  exposes everything as `SupCore`.
//
//  Principle
//  ---------
//  With LINEAR boundary conditions (each fault axis either traction-free or
//  displacement-fixed, no friction/inequality), the BEM response is linear in
//  the loading. Any combination of
//      * an Andersonian remote stress whose magnitudes grow linearly with depth,
//      * an (optional) uniform Andersonian remote,
//      * a fluid pressure inside each fault (uniform and/or depth gradient),
//      * a thermal field  T(z) = T0 + G.depth  (uniform + gradient parts),
//  is therefore an exact weighted sum of a few unit "basis" simulations:
//
//      field(params) = sum_k  alpha_k(params) * field_k
//
//  Phase 1 (compute) runs the arch wasm module once per basis and stores
//  field_k (fault Burgers vectors, grid stress and displacement). Phase 2 only
//  evaluates alpha(params) and the weighted sum: a few milliseconds.
//
//  Conventions: SI units, COMPRESSION NEGATIVE, stress flat as
//  [xx, xy, xz, yy, yz, zz], z up (z < 0 below the free surface),
//  fault local frame (normal, strike, dip).
// =============================================================================

(function (root) {
    "use strict";

    const PROJECT_VERSION = 1;
    const G_ACC = 9.81;
    const AXES = ["normal", "strike", "dip"];
    const STRESS_INDEX = { xx: 0, xy: 1, xz: 2, yy: 3, yz: 4, zz: 5 };
    const ANDERSON_COMPS = ["xx", "xy", "yy", "zz"]; // one principal axis is vertical

    const rad = (d) => (d * Math.PI) / 180;
    // Python's round(): half to even (keeps the meshes identical to core.py)
    function pyRound(x) {
        const r = Math.round(x);
        return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
    }
    function linspace(a, b, n) {
        const out = new Float64Array(n);
        for (let i = 0; i < n; ++i) out[i] = n === 1 ? a : a + ((b - a) * i) / (n - 1);
        return out;
    }
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

    // =========================================================================
    // Fault geometry
    // =========================================================================
    /** Minimal Gocad TSurf reader -> [{name, V: Float64Array, T: Int32Array}] */
    function readTSurf(text) {
        const surfaces = [];
        let name = null, vmap = new Map(), pos = [], idx = [];
        const flush = () => {
            if (pos.length && idx.length) {
                surfaces.push({ name: name || `surface${surfaces.length}`,
                                V: Float64Array.from(pos), T: Int32Array.from(idx) });
            }
        };
        const reset = () => { name = null; vmap = new Map(); pos = []; idx = []; };
        for (const line of text.split(/\r?\n/)) {
            const f = line.trim().split(/\s+/);
            if (!f[0]) continue;
            const key = f[0];
            if (key === "GOCAD") { flush(); reset(); }
            else if (key === "name:" && f.length > 1) name = f[1];
            else if (key.startsWith("name:")) name = key.slice(5) || f[1] || null;
            else if (key === "VRTX" || key === "PVRTX") {
                vmap.set(+f[1], pos.length / 3);
                pos.push(+f[2], +f[3], +f[4]);
            } else if (key === "ATOM") vmap.set(+f[1], vmap.get(+f[2]));
            else if (key === "TRGL") idx.push(vmap.get(+f[1]), vmap.get(+f[2]), vmap.get(+f[3]));
            else if (key === "END") { flush(); reset(); }
        }
        flush();
        return surfaces;
    }

    /** Wavefront OBJ (v / f only, polygons fan-triangulated) -> {V, T} */
    function readOBJ(text) {
        const pos = [], idx = [];
        for (const line of text.split(/\r?\n/)) {
            const f = line.trim().split(/\s+/);
            if (f[0] === "v") pos.push(+f[1], +f[2], +f[3]);
            else if (f[0] === "f") {
                const nv = pos.length / 3;
                const ids = f.slice(1).map((s) => { const i = parseInt(s, 10); return i < 0 ? nv + i : i - 1; });
                for (let k = 1; k + 1 < ids.length; ++k) idx.push(ids[0], ids[k], ids[k + 1]);
            }
        }
        return { V: Float64Array.from(pos), T: Int32Array.from(idx) };
    }

    /** Merge duplicated vertices (STL soups) and drop degenerate triangles. */
    function weldMesh(V, T) {
        const map = new Map(), P = [], remap = new Int32Array(V.length / 3);
        for (let i = 0; i < remap.length; ++i) {
            const key = `${V[3 * i]},${V[3 * i + 1]},${V[3 * i + 2]}`;
            let j = map.get(key);
            if (j === undefined) { j = P.length / 3; map.set(key, j); P.push(V[3 * i], V[3 * i + 1], V[3 * i + 2]); }
            remap[i] = j;
        }
        const out = [];
        for (let t = 0; t < T.length; t += 3) {
            const a = remap[T[t]], b = remap[T[t + 1]], c = remap[T[t + 2]];
            if (a !== b && b !== c && a !== c) out.push(a, b, c);
        }
        return { V: Float64Array.from(P), T: Int32Array.from(out) };
    }

    /** Planar rectangular fault (strike from North, clockwise; dip to the right of the strike). */
    function rectFault({ center, strike, dip, length, top, bottom, h = 500.0 }) {
        const s = rad(strike), d = rad(dip);
        const us = [Math.sin(s), Math.cos(s), 0.0];
        const ud = [Math.cos(s) * Math.cos(d), -Math.sin(s) * Math.cos(d), -Math.sin(d)];
        const width = (top - bottom) / Math.sin(d);
        const n1 = Math.max(2, pyRound(length / h)), n2 = Math.max(2, pyRound(width / h));
        const p0 = [0, 1, 2].map((k) => [center[0], center[1], top][k] - 0.5 * length * us[k]);
        const P = [];
        for (let j = 0; j <= n2; ++j)
            for (let i = 0; i <= n1; ++i)
                for (let k = 0; k < 3; ++k) P.push(p0[k] + (length * i / n1) * us[k] + (width * j / n2) * ud[k]);
        return { V: Float64Array.from(P), T: Int32Array.from(gridTriangles(n1, n2)) };
    }

    function gridTriangles(n1, n2) {
        const T = [];
        for (let j = 0; j < n2; ++j)
            for (let i = 0; i < n1; ++i) {
                const v0 = j * (n1 + 1) + i, v1 = v0 + 1, v2 = v0 + n1 + 1;
                T.push(v0, v1, v2, v1, v2 + 1, v2);
            }
        return T;
    }

    /** Ramanujan's approximation. */
    const ellipsePerimeter = (a, b) => Math.PI * (3 * (a + b) - Math.sqrt((3 * a + b) * (a + 3 * b)));

    /** Triangulation of the ellipse (u/a)^2 + (v/b)^2 <= 1 by concentric rings of
     *  roughly constant edge length h, stitched ring to ring (counter-clockwise). */
    function ellipseMesh(a, b, h) {
        const nr = Math.max(2, Math.ceil((0.5 * (a + b)) / h));
        const uv = [[0.0, 0.0]], rings = [[0]];
        let mPrev = 1;
        for (let k = 1; k <= nr; ++k) {
            const r = k / nr;
            const m = Math.max(6, mPrev, pyRound(ellipsePerimeter(r * a, r * b) / h));
            const t0 = (Math.PI / m) * (k % 2); // stagger the rings: better triangles
            const ring = [];
            for (let i = 0; i < m; ++i) {
                const t = t0 + (2.0 * Math.PI * i) / m;
                ring.push(uv.length);
                uv.push([r * a * Math.cos(t), r * b * Math.sin(t)]);
            }
            rings.push(ring);
            mPrev = m;
        }
        const TWO_PI = 2.0 * Math.PI;
        const ang = uv.map(([u, v]) => { const t = Math.atan2(v / b, u / a) % TWO_PI; return t < 0 ? t + TWO_PI : t; });
        const argmin = (ids) => ids.reduce((best, p, i) => (ang[p] < ang[ids[best]] ? i : best), 0);

        const T = [];
        for (let r = 0; r + 1 < rings.length; ++r) {
            let inner = rings[r], outer = rings[r + 1];
            if (inner.length === 1) { // central fan
                for (let j = 0; j < outer.length; ++j) T.push(inner[0], outer[j], outer[(j + 1) % outer.length]);
                continue;
            }
            const mi = inner.length, mo = outer.length;
            const i0 = argmin(inner), j0 = argmin(outer); // start both walks on the same side of the origin
            inner = inner.slice(i0).concat(inner.slice(0, i0));
            outer = outer.slice(j0).concat(outer.slice(0, j0));
            const aIn = (i) => ang[inner[i % mi]] + TWO_PI * Math.floor(i / mi);
            const aOut = (j) => ang[outer[j % mo]] + TWO_PI * Math.floor(j / mo);
            let i = 0, j = 0;
            while (i < mi || j < mo) {
                if (j < mo && (i >= mi || aOut(j + 1) <= aIn(i + 1))) {
                    T.push(inner[i % mi], outer[j % mo], outer[(j + 1) % mo]);
                    j += 1;
                } else {
                    T.push(inner[i % mi], outer[j % mo], inner[(i + 1) % mi]);
                    i += 1;
                }
            }
        }
        return { uv, T };
    }

    /** Structured triangulation of [-a,a] x [-b,b]. */
    function rectangleMesh(a, b, h) {
        const n1 = Math.max(2, pyRound((2 * a) / h)), n2 = Math.max(2, pyRound((2 * b) / h));
        const U = linspace(-a, a, n1 + 1), W = linspace(-b, b, n2 + 1), uv = [];
        for (let j = 0; j <= n2; ++j) for (let i = 0; i <= n1; ++i) uv.push([U[i], W[j]]);
        return { uv, T: gridTriangles(n1, n2) };
    }

    /** Fault with an elliptical (or rectangular) tipline and an optional curvature
     *  w(u, v) = bend_strike (u/a)^2 + bend_dip (v/b)^2 along the normal (u along
     *  strike, v down dip; bend_dip > 0: listric). */
    function parametricFault({ center, strike, dip, length, top, bottom, h = 500.0, tipline = "ellipse",
                               bend_strike = 0.0, bend_dip = 0.0 }) {
        const s = rad(strike), d = rad(dip);
        const us = [Math.sin(s), Math.cos(s), 0.0];
        const ud = [Math.cos(s) * Math.cos(d), -Math.sin(s) * Math.cos(d), -Math.sin(d)];
        const un = cross(us, ud);
        const a = 0.5 * length, b = (0.5 * (top - bottom)) / Math.sin(d);
        const { uv, T } = (tipline === "ellipse" ? ellipseMesh : rectangleMesh)(a, b, h);
        const c = [center[0], center[1], 0.5 * (top + bottom)];
        const V = new Float64Array(uv.length * 3);
        uv.forEach(([u, v], i) => {
            const w = bend_strike * (u / a) ** 2 + bend_dip * (v / b) ** 2;
            for (let k = 0; k < 3; ++k) V[3 * i + k] = c[k] + u * us[k] + v * ud[k] + w * un[k];
        });
        return { V, T: Int32Array.from(T) };
    }

    /** Geometry of one fault entry of a spec -> {V, T} (flat typed arrays). */
    function faultGeometry(f) {
        if (f.vertices) return { V: Float64Array.from(f.vertices), T: Int32Array.from(f.triangles) };
        if (f.surface) return parametricFault(f.surface);
        if (f.rect) return rectFault(f.rect);
        throw new Error(`fault '${f.name}' has no geometry (need 'vertices'/'triangles', 'surface' or 'rect')`);
    }

    // =========================================================================
    // Grids (observation points)
    // =========================================================================
    /** Points of a grid spec in VTK order (first index fastest) -> {points (flat), dims} */
    function gridPoints(g) {
        let P, dims;
        if (g.type === "hplane") {
            const x = linspace(g.xmin, g.xmax, g.nx), y = linspace(g.ymin, g.ymax, g.ny);
            P = [];
            for (let j = 0; j < g.ny; ++j) for (let i = 0; i < g.nx; ++i) P.push(x[i], y[j], g.z);
            dims = [g.nx, g.ny, 1];
        } else if (g.type === "vplane") {
            const u = linspace(0, 1, g.nu), z = linspace(g.zmin, g.zmax, g.nz);
            P = [];
            for (let j = 0; j < g.nz; ++j)
                for (let i = 0; i < g.nu; ++i)
                    P.push(g.x1 + u[i] * (g.x2 - g.x1), g.y1 + u[i] * (g.y2 - g.y1), z[j]);
            dims = [g.nu, g.nz, 1];
        } else if (g.type === "volume") {
            const b = g.bounds, [nx, ny, nz] = g.dims;
            const x = linspace(b[0], b[1], nx), y = linspace(b[2], b[3], ny), z = linspace(b[4], b[5], nz);
            P = [];
            for (let k = 0; k < nz; ++k) for (let j = 0; j < ny; ++j) for (let i = 0; i < nx; ++i) P.push(x[i], y[j], z[k]);
            dims = [nx, ny, nz];
        } else throw new Error(`unknown grid type '${g.type}'`);
        return { points: Float64Array.from(P), dims };
    }

    function gridNPoints(g) {
        if (g.type === "hplane") return g.nx * g.ny;
        if (g.type === "vplane") return g.nu * g.nz;
        return g.dims[0] * g.dims[1] * g.dims[2];
    }

    // =========================================================================
    // Basis simulations
    // =========================================================================
    /** A fluid pressure is a normal TRACTION: it needs a traction-free normal axis. */
    const pressurizable = (f) => !!f.pressure && f.bc.normal === "free";

    /** The ordered list of unit simulations implied by a spec. */
    function basisList(spec) {
        const L = spec.loads, out = [];
        const on = (k, dflt) => (L[k] === undefined ? dflt : !!L[k]);
        if (on("remote_gradient", true)) for (const c of ANDERSON_COMPS) out.push({ name: `grad_${c}`, kind: "remote_grad", comp: c });
        if (on("remote_uniform", false)) for (const c of ANDERSON_COMPS) out.push({ name: `uni_${c}`, kind: "remote_uni", comp: c });
        spec.faults.forEach((f, i) => {
            if (!pressurizable(f)) return;
            if (on("pressure_uniform", true)) out.push({ name: `p0:${f.name}`, kind: "pressure_uni", fault: i });
            if (on("pressure_gradient", false)) out.push({ name: `pg:${f.name}`, kind: "pressure_grad", fault: i });
        });
        if (on("thermal", false)) out.push({ name: "th_uni", kind: "thermal_uni" }, { name: "th_grad", kind: "thermal_grad" });
        return out;
    }

    function validateSpec(spec) {
        const errs = [];
        if (!spec.faults || !spec.faults.length) errs.push("no fault");
        if (!basisList(spec).length) errs.push("no loading selected (0 simulation)");
        if (spec.half_space !== false) {
            for (const g of spec.grids || []) {
                const { points } = gridPoints(g);
                for (let i = 2; i < points.length; i += 3) {
                    if (points[i] > 1e-9) { errs.push(`grid '${g.name}' has points above the free surface (z > 0); they will be NaN`); break; }
                }
            }
        }
        return errs;
    }

    /**
     * Observation layout of a spec: the grids, and every VALID point of every
     * grid concatenated in one flat array `all` (points above the free surface
     * of a half-space are skipped and stay NaN). owner[q] = [grid, point].
     */
    function observationLayout(spec) {
        const hs = spec.half_space !== false, owner = [], all = [];
        const grids = (spec.grids || []).map((g, gi) => {
            const { points, dims } = gridPoints(g);
            const n = points.length / 3;
            for (let i = 0; i < n; ++i) {
                if (hs && points[3 * i + 2] > 1e-9) continue;
                owner.push([gi, i]);
                all.push(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            }
            return { spec: g, points, dims, n };
        });
        return { grids, owner, all };
    }

    /**
     * The arch model of a spec, ready to solve any of its bases. Used by
     * compute() below (one thread) and by worker.js (one session per worker).
     *     s.solve(k)          -> Burgers vectors (ntot*3, local) of basis k
     *     s.evaluate(c0, c1)  -> {displ, stress} at points [c0, c1) of the layout,
     *                            TOTAL fields (remote + perturbation), still linear
     */
    function createSession(M, spec) {
        const mat = spec.material, sol = spec.solver || {};
        const model = new M.Model();
        model.setHalfSpace(spec.half_space !== false);
        model.setMaterial(mat.poisson, mat.young, mat.density);

        const faults = [], surfaces = [];
        for (const f of spec.faults) {
            const { V, T } = faultGeometry(f);
            const s = model.addSurface(Array.from(V), Array.from(T));
            for (const ax of AXES) s.setBcType(ax, f.bc[ax]);
            faults.push({ V, T });
            surfaces.push(s);
        }
        const ntri = faults.map(({ T }) => T.length / 3);
        const zeros = ntri.map((n) => new Array(n).fill(0.0));
        const bases = basisList(spec), layout = observationLayout(spec);
        let pp = null;

        function setLoading(b) {
            model.clearRemotes(); // also drops the thermal field
            spec.faults.forEach((f, i) => { if (f.bc.normal === "free") surfaces[i].setBcValues("normal", zeros[i]); });
            const kind = b.kind;
            if (kind === "remote_grad" || kind === "remote_uni") {
                const c = STRESS_INDEX[b.comp], grad = kind === "remote_grad";
                model.addRemote(new M.UserRemote((x, y, z) => {
                    const s = [0, 0, 0, 0, 0, 0];
                    s[c] = grad ? z : 1.0;
                    return s;
                }, true));
            } else if (kind === "pressure_uni" || kind === "pressure_grad") {
                // A fluid pressure p inside the fault is a normal traction BC of +p.
                const i = b.fault, { V, T } = faults[i], vals = new Array(T.length / 3);
                for (let t = 0; t < vals.length; ++t) {
                    vals[t] = kind === "pressure_uni" ? 1.0 : -(V[3 * T[3 * t] + 2] + V[3 * T[3 * t + 1] + 2] + V[3 * T[3 * t + 2] + 2]) / 3;
                }
                surfaces[i].setBcValues("normal", vals);
            } else if (kind === "thermal_uni" || kind === "thermal_grad") {
                // alpha = 1, T_ref = 0 and dT = 1 or dT = depth (1 degree per m)
                const tf = new M.TemperatureField();
                tf.setFunction(kind === "thermal_uni" ? () => 1.0 : (x, y, z) => -z);
                tf.setReferenceTemperature(0.0);
                model.setThermalExpansion(1.0);
                model.setTemperatureField(tf);
            } else throw new Error(kind);
            // (remotes and temperature fields are never deleted: the model keeps
            //  pointers to them, and a session lives as long as its worker)
        }

        return {
            faults, ntri, ntot: ntri.reduce((a, b) => a + b, 0), nbDof: model.nbDof(), bases, layout,
            solve(k) {
                setLoading(bases[k]);
                const solver = new M.Solver(model);
                solver.select(sol.name || "seidel");
                solver.setArgs(`eps=${sol.eps ?? 1e-9} maxIter=${sol.maxIter ?? 1000}`);
                solver.run(true);
                solver.delete();
                if (pp) pp.delete();
                pp = new M.Postprocess(model);
                pp.setNbCores(1); // no threads in this wasm build
                return Float64Array.from(pp.burgers(true, true));
            },
            evaluate(c0, c1) {
                if (c1 <= c0) return { displ: new Float64Array(0), stress: new Float64Array(0) };
                const pts = layout.all.slice(3 * c0, 3 * c1);
                return { displ: Float64Array.from(pp.displ(pts)), stress: Float64Array.from(pp.stress(pts)) };
            },
            delete() { if (pp) pp.delete(); model.delete(); },
        };
    }

    /** Collects the results of the (basis, chunk) work units into project arrays. */
    function createAccumulator(spec, ntri) {
        const bases = basisList(spec), nb = bases.length, layout = observationLayout(spec);
        const ntot = ntri.reduce((a, b) => a + b, 0);
        const faultBurgers = new Float64Array(nb * ntot * 3);
        const gDispl = layout.grids.map((g) => new Float32Array(nb * g.n * 3).fill(NaN));
        const gStress = layout.grids.map((g) => new Float32Array(nb * g.n * 6).fill(NaN));
        return {
            setBurgers(k, burg) { faultBurgers.set(burg, k * ntot * 3); },
            setChunk(k, c0, displ, stress) {
                for (let q = 0; q < displ.length / 3; ++q) {
                    const [gi, p] = layout.owner[c0 + q], o = k * layout.grids[gi].n + p;
                    for (let a = 0; a < 3; ++a) gDispl[gi][3 * o + a] = displ[3 * q + a];
                    for (let a = 0; a < 6; ++a) gStress[gi][6 * o + a] = stress[6 * q + a];
                }
            },
            project(faults, elapsed) {
                const meta = {
                    version: PROJECT_VERSION,
                    created: new Date().toISOString().slice(0, 19),
                    spec: { ...spec, faults: spec.faults.map(({ vertices, triangles, ...rest }) => rest) },
                    bases, ntri,
                    grids: layout.grids.map((g) => ({ spec: g.spec, dims: g.dims })),
                    elapsed,
                };
                return makeProject(meta, faults, faultBurgers,
                                   layout.grids.map((g, gi) => ({ points: g.points, displ: gDispl[gi], stress: gStress[gi] })));
            },
        };
    }

    /**
     * Run every basis simulation of `spec` on one thread with the arch wasm
     * module `M` and return a project (same content as the .npz of core.py).
     * The page spreads the same work over a pool of workers instead.
     */
    function compute(M, spec, progress = () => {}) {
        const tStart = Date.now();
        const s = createSession(M, spec), nb = s.bases.length, npts = s.layout.owner.length;
        const acc = createAccumulator(spec, s.ntri);
        progress(0, nb, `model: ${s.faults.length} faults, ${s.ntot} triangles, ${s.nbDof} dof, ` +
                        `${nb} simulations, ${npts} observation points`);
        for (let k = 0; k < nb; ++k) {
            const t0 = Date.now();
            acc.setBurgers(k, s.solve(k));
            const r = s.evaluate(0, npts);
            acc.setChunk(k, 0, r.displ, r.stress);
            progress(k + 1, nb, `[${k + 1}/${nb}] ${s.bases[k].name}: ${((Date.now() - t0) / 1e3).toFixed(1)} s`);
        }
        const prj = acc.project(s.faults, (Date.now() - tStart) / 1e3);
        s.delete();
        return prj;
    }

    // =========================================================================
    // Project (phase 2)
    // =========================================================================
    /** Assemble a project from its meta and arrays (also used by the .npz reader). */
    function makeProject(meta, faultArrays, faultBurgers, gridArrays) {
        if ((meta.version || 0) > PROJECT_VERSION) throw new Error(`project version ${meta.version} is newer than this code`);
        const spec = meta.spec;
        return {
            meta, spec, bases: meta.bases,
            faults: spec.faults.map((f, i) => ({ name: f.name, bc: f.bc, V: Float64Array.from(faultArrays[i].V), T: Int32Array.from(faultArrays[i].T) })),
            faultBurgers, // (nb, ntri, 3) local (n, s, d), flat
            ntot: faultBurgers.length / 3 / meta.bases.length,
            grids: meta.grids.map((g, gi) => ({
                spec: g.spec, name: g.spec.name, type: g.spec.type, dims: g.dims,
                n: gridArrays[gi].points.length / 3, ...gridArrays[gi],
            })),
        };
    }

    const kinds = (prj) => new Set(prj.bases.map((b) => b.kind));

    /** [{fault, name, uni, grad}] of the pressurized faults. */
    function pressureFaults(prj) {
        const out = new Map();
        for (const b of prj.bases) {
            if (!b.kind.startsWith("pressure")) continue;
            const e = out.get(b.fault) || { fault: b.fault, name: prj.faults[b.fault].name, uni: false, grad: false };
            e[b.kind === "pressure_uni" ? "uni" : "grad"] = true;
            out.set(b.fault, e);
        }
        return [...out.values()].sort((a, b) => a.fault - b.fault);
    }

    /** sum_k alpha_k * basis_k over a flat (nb, n) array */
    function weighted(alpha, arr, n, out) {
        out = out || new Float64Array(n);
        out.fill(0);
        for (let k = 0; k < alpha.length; ++k) {
            const a = alpha[k];
            if (a === 0) continue;
            const o = k * n;
            for (let i = 0; i < n; ++i) out[i] += a * arr[o + i];
        }
        return out;
    }

    /** -> {fb: (ntri*3), grids: [{displ (n*3), stress (n*6)}]} */
    function superpose(prj, alpha) {
        return {
            fb: weighted(alpha, prj.faultBurgers, prj.ntot * 3),
            grids: prj.grids.map((g) => ({ displ: weighted(alpha, g.displ, g.n * 3), stress: weighted(alpha, g.stress, g.n * 6) })),
        };
    }

    // =========================================================================
    // Parameters -> superposition weights
    // =========================================================================
    function defaultParams(spec) {
        return {
            theta: 30.0,                 // azimuth of SHmax, degrees clockwise from North (+y)
            Rbar: 1.5,                   // [0,1] normal, [1,2] strike-slip, [2,3] reverse
            rho: spec.material.density,  // Sv = rho g depth (kg/m3)
            dsg: 10.0,                   // differential stress gradient (S1 - S3), MPa/km
            uni_v: 0.0,                  // uniform remote: vertical stress magnitude, MPa (compression > 0)
            uni_d: 0.0,                  // uniform remote: differential stress, MPa
            pressure: {},                // fault name -> {p0: MPa, pg: MPa/km}
            thermal: { alpha: 1e-5, t_surf: 15.0, t_ref: 15.0, grad: 30.0 }, // 1/C, C, C, C/km
        };
    }

    const regime = (Rbar) => (Rbar <= 1.0 ? "normal" : Rbar <= 2.0 ? "strike-slip" : "reverse");

    /** Principal MAGNITUDES (compression positive) [Sh, SH, Sv] for the regime
     *  coded by Rbar, the vertical stress V and the differential stress D. */
    function andersonMagnitudes(Rbar, V, D) {
        Rbar = Math.min(Math.max(Rbar, 0.0), 3.0);
        if (Rbar <= 1.0) { const S3 = V - D; return [S3, S3 + Rbar * D, V]; }
        if (Rbar <= 2.0) { const S3 = V - (2.0 - Rbar) * D; return [S3, S3 + D, V]; }
        return [V + (Rbar - 2.0) * D, V + D, V];
    }

    /** -> {xx, xy, yy, zz} with SH at azimuth theta (clockwise from North = +y). */
    function andersonTensor(theta, Sh, SH, Sv) {
        const t = rad(theta), s = Math.sin(t), c = Math.cos(t);
        return { xx: Sh * c * c + SH * s * s, xy: (SH - Sh) * s * c, yy: Sh * s * s + SH * c * c, zz: Sv };
    }

    function alphaFromParams(bases, faults, p) {
        const a = new Float64Array(bases.length);
        let [Sh, SH, Sv] = andersonMagnitudes(p.Rbar, p.rho * G_ACC, p.dsg * 1e3);
        const grad = andersonTensor(p.theta, Sh, SH, Sv); // sigma = z * S (z < 0 -> compressive), Pa/m
        [Sh, SH, Sv] = andersonMagnitudes(p.Rbar, p.uni_v * 1e6, p.uni_d * 1e6);
        const uni = andersonTensor(p.theta, Sh, SH, Sv);  // sigma = -S, Pa
        const th = p.thermal;
        const pr = (b) => p.pressure[faults[b.fault].name] || {};
        bases.forEach((b, k) => {
            switch (b.kind) {
                case "remote_grad": a[k] = grad[b.comp]; break;
                case "remote_uni": a[k] = -uni[b.comp]; break;
                case "pressure_uni": a[k] = (pr(b).p0 || 0) * 1e6; break;
                case "pressure_grad": a[k] = (pr(b).pg || 0) * 1e3; break;
                case "thermal_uni": a[k] = th.alpha * (th.t_surf - th.t_ref); break;
                case "thermal_grad": a[k] = th.alpha * th.grad * 1e-3; break;
            }
        });
        return a;
    }

    // =========================================================================
    // Derived fields
    // =========================================================================
    const GRID_FIELDS = ["sigma1 (most compressive)", "sigma2", "sigma3 (least compressive)",
                         "Mean stress", "Von Mises", "Max shear (s1-s3)/2",
                         "Sxx", "Sxy", "Sxz", "Syy", "Syz", "Szz",
                         "Ux", "Uy", "Uz", "|U|"];
    const FAULT_FIELDS = ["Opening (normal)", "Strike slip", "Dip slip", "Shear slip |s|", "|Burgers|"];
    const fieldUnit = (name) => (name.startsWith("U") || name.startsWith("|U") ? "m" : "MPa");

    /** Eigenvalues of a symmetric 3x3, ascending (col 0 = most compressive). */
    function eigSym3(xx, xy, xz, yy, yz, zz, out) {
        const p1 = xy * xy + xz * xz + yz * yz;
        if (p1 === 0) {
            const e = [xx, yy, zz].sort((a, b) => a - b);
            out[0] = e[0]; out[1] = e[1]; out[2] = e[2];
            return;
        }
        const q = (xx + yy + zz) / 3;
        const a = xx - q, b = yy - q, c = zz - q;
        const p = Math.sqrt((a * a + b * b + c * c + 2 * p1) / 6);
        const det = a * (b * c - yz * yz) - xy * (xy * c - yz * xz) + xz * (xy * yz - b * xz);
        let r = det / (2 * p * p * p);
        r = Math.max(-1, Math.min(1, r));
        const phi = Math.acos(r) / 3;
        const e1 = q + 2 * p * Math.cos(phi);                       // largest
        const e3 = q + 2 * p * Math.cos(phi + (2 * Math.PI) / 3);   // smallest
        out[0] = e3; out[1] = 3 * q - e1 - e3; out[2] = e1;
    }

    /** Scalar field (MPa for stresses, m for displacements) on n points. */
    function gridField(name, displ, stress) {
        const n = displ.length / 3, out = new Float64Array(n);
        if (name === "Ux" || name === "Uy" || name === "Uz") {
            const c = "xyz".indexOf(name[1]);
            for (let i = 0; i < n; ++i) out[i] = displ[3 * i + c];
        } else if (name === "|U|") {
            for (let i = 0; i < n; ++i) out[i] = Math.hypot(displ[3 * i], displ[3 * i + 1], displ[3 * i + 2]);
        } else if (name[0] === "S" && name.length === 3) {
            const c = STRESS_INDEX[name.slice(1)];
            for (let i = 0; i < n; ++i) out[i] = stress[6 * i + c] / 1e6;
        } else if (name === "Mean stress") {
            for (let i = 0; i < n; ++i) out[i] = (stress[6 * i] + stress[6 * i + 3] + stress[6 * i + 5]) / 3e6;
        } else if (name === "Von Mises") {
            for (let i = 0; i < n; ++i) {
                const o = 6 * i, xx = stress[o], xy = stress[o + 1], xz = stress[o + 2], yy = stress[o + 3], yz = stress[o + 4], zz = stress[o + 5];
                out[i] = Math.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (xy * xy + xz * xz + yz * yz)) / 1e6;
            }
        } else {
            const e = [0, 0, 0];
            const pick = name.startsWith("sigma1") ? (e) => e[0] : name.startsWith("sigma2") ? (e) => e[1]
                : name.startsWith("sigma3") ? (e) => e[2] : name.startsWith("Max shear") ? (e) => 0.5 * (e[2] - e[0]) : null;
            if (!pick) throw new Error(name);
            for (let i = 0; i < n; ++i) {
                const o = 6 * i;
                if (!Number.isFinite(stress[o])) { out[i] = NaN; continue; }
                eigSym3(stress[o], stress[o + 1], stress[o + 2], stress[o + 3], stress[o + 4], stress[o + 5], e);
                out[i] = pick(e) / 1e6;
            }
        }
        return out;
    }

    /** burgers (ntri*3) local (normal, strike, dip) -> scalar per triangle (m). */
    function faultField(name, b) {
        const n = b.length / 3, out = new Float64Array(n);
        for (let i = 0; i < n; ++i) {
            const bn = b[3 * i], bs = b[3 * i + 1], bd = b[3 * i + 2];
            out[i] = name.startsWith("Opening") ? bn : name === "Strike slip" ? bs : name === "Dip slip" ? bd
                : name.startsWith("Shear") ? Math.hypot(bs, bd) : Math.hypot(bn, bs, bd);
        }
        return out;
    }

    /** [p, 100-p] percentiles of the finite values (numpy's linear interpolation). */
    function robustRange(values, clip = 2.0) {
        const v = Float64Array.from(values).filter(Number.isFinite).sort();
        if (!v.length) return [0, 1];
        const pct = (q) => {
            const x = (q / 100) * (v.length - 1), i = Math.floor(x), f = x - i;
            return i + 1 < v.length ? v[i] * (1 - f) + v[i + 1] * f : v[i];
        };
        let lo = pct(clip), hi = pct(100 - clip);
        if (hi <= lo) { const m = Math.max(Math.abs(lo), 1e-12); lo -= 0.5 * m; hi += 0.5 * m; }
        return [lo, hi];
    }

    // =========================================================================
    // Demo model (identical to core.py's)
    // =========================================================================
    function demoSpec() {
        const faults = [["F1", [0.0, 0.0], 0.0, 70.0, 8000.0, 700.0, 0.0],
                        ["F2", [3500.0, 2500.0], 35.0, 60.0, 6000.0, 0.0, 600.0],
                        ["F3", [-3000.0, -3000.0], 120.0, 80.0, 5000.0, -500.0, 300.0]]
            .map(([name, c, strike, dip, L, bs, bd]) => ({
                name, bc: { normal: "free", strike: "free", dip: "free" }, pressure: true,
                surface: { center: c, strike, dip, length: L, top: -500.0, bottom: -5000.0, h: 400.0,
                           tipline: "ellipse", bend_strike: bs, bend_dip: bd },
            }));
        return {
            name: "demo",
            material: { young: 30e9, poisson: 0.25, density: 2700.0 },
            half_space: true,
            faults,
            loads: { remote_gradient: true, remote_uniform: false, pressure_uniform: true, pressure_gradient: false, thermal: true },
            grids: [
                { name: "z=-2.5km", type: "hplane", z: -2500.0, xmin: -9000.0, xmax: 9000.0, ymin: -9000.0, ymax: 9000.0, nx: 61, ny: 61 },
                { name: "section", type: "vplane", x1: -9000.0, y1: -1000.0, x2: 9000.0, y2: -1000.0, zmin: -8000.0, zmax: 0.0, nu: 61, nz: 31 },
                { name: "volume", type: "volume", bounds: [-9000.0, 9000.0, -9000.0, 9000.0, -8000.0, -100.0], dims: [31, 31, 16] },
            ],
            solver: { name: "seidel", eps: 1e-9, maxIter: 1000 },
        };
    }

    const api = {
        PROJECT_VERSION, G_ACC, AXES, STRESS_INDEX, ANDERSON_COMPS, GRID_FIELDS, FAULT_FIELDS,
        readTSurf, readOBJ, weldMesh, rectFault, parametricFault, faultGeometry, ellipseMesh,
        gridPoints, gridNPoints, pressurizable, basisList, validateSpec,
        observationLayout, createSession, createAccumulator, compute,
        makeProject, kinds, pressureFaults, superpose, defaultParams, regime,
        andersonMagnitudes, andersonTensor, alphaFromParams,
        fieldUnit, gridField, faultField, robustRange, demoSpec,
    };
    if (typeof module === "object" && module.exports) module.exports = api;
    root.SupCore = api;
})(typeof self !== "undefined" ? self : globalThis);
