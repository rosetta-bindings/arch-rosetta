// =============================================================================
//  Phase 1 in the browser: the n basis simulations on a pool of workers.
//
//  Python's core.compute() runs one basis after the other and post-processes
//  the grids with ParallelPostprocess on n cores. The wasm build has no
//  threads, so the page parallelises one level up: the work is cut into
//  (basis, chunk of observation points) units, each worker owns a full arch
//  model, and a worker is preferably given another chunk of the basis it has
//  already solved (a re-solve costs a few seconds, a chunk some tens).
// =============================================================================
/* global SupCore */

export function runCompute(spec, { nWorkers, archUrl, onLog = () => {}, onProgress = () => {} }) {
    const tStart = performance.now();
    const bases = SupCore.basisList(spec), nb = bases.length;
    const npts = SupCore.observationLayout(spec).owner.length;
    const faults = spec.faults.map(SupCore.faultGeometry);

    const W = Math.max(1, Math.min(nWorkers, nb * Math.max(1, Math.ceil(npts / 100))));
    const S = npts ? Math.max(1, Math.ceil((3 * W) / nb), Math.ceil(npts / 1500)) : 1; // chunks per basis
    const units = [];
    for (let k = 0; k < nb; ++k) {
        for (let s = 0; s < S; ++s) {
            const c0 = Math.floor((npts * s) / S), c1 = Math.floor((npts * (s + 1)) / S);
            if (c1 > c0 || npts === 0) units.push({ id: units.length, k, c0, c1, state: "pending" });
        }
    }
    const remaining = new Array(nb).fill(0);
    units.forEach((u) => remaining[u.k]++);
    const work = units.reduce((s, u) => s + (u.c1 - u.c0) + 200, 0); // + a solve-ish constant per unit
    let done = 0, acc = null, finished = false;
    const workers = [];

    let resolve, reject;
    const promise = new Promise((res, rej) => { resolve = res; reject = rej; });

    const stopAll = () => { finished = true; workers.forEach((w) => w.worker.terminate()); };
    const fail = (err) => { if (!finished) { stopAll(); reject(err); } };

    function next(w) {
        const pending = units.filter((u) => u.state === "pending");
        if (!pending.length) return;
        const busy = new Set(workers.filter((o) => o !== w && o.unit).map((o) => o.unit.k));
        const u = pending.find((p) => p.k === w.current) || pending.find((p) => !busy.has(p.k)) || pending[0];
        u.state = "running";
        w.unit = u;
        w.worker.postMessage({ type: "task", id: u.id, k: u.k, c0: u.c0, c1: u.c1 });
    }

    onLog(`${nb} simulations x ${npts} observation points, ${units.length} work units on ${W} workers`);
    for (let i = 0; i < W; ++i) {
        const w = { i, worker: new Worker(new URL("./worker.js", import.meta.url)), current: -1, unit: null };
        workers.push(w);
        w.worker.onerror = (e) => fail(new Error(`worker ${i}: ${e.message || "failed to load"}`));
        w.worker.onmessage = ({ data: m }) => {
            if (finished) return;
            if (m.type === "error") return fail(new Error(`worker ${i}: ${m.message}`));
            if (m.type === "ready") {
                if (!acc) {
                    acc = SupCore.createAccumulator(spec, m.ntri);
                    onLog(`model: ${faults.length} faults, ${m.ntot} triangles, ${m.nbDof} dof`);
                }
                return next(w);
            }
            // done
            const u = units[m.id];
            if (m.burgers) {
                acc.setBurgers(m.k, m.burgers);
                let mx = 0;
                for (const v of m.burgers) mx = Math.max(mx, Math.abs(v));
                onLog(`[${m.k + 1}/${nb}] ${bases[m.k].name}: solved in ${m.tSolve.toFixed(2)} s on worker ${i}, max |b| = ${mx.toExponential(3)}`);
            }
            acc.setChunk(m.k, m.c0, m.displ, m.stress);
            u.state = "done";
            w.current = m.k;
            w.unit = null;
            done += u.c1 - u.c0 + 200;
            onProgress(done / work);
            if (--remaining[m.k] === 0 && npts) onLog(`[${m.k + 1}/${nb}] ${bases[m.k].name}: ${npts} points done`);
            if (units.every((x) => x.state === "done")) {
                stopAll();
                const elapsed = (performance.now() - tStart) / 1e3;
                onLog(`done in ${elapsed.toFixed(1)} s`);
                resolve(acc.project(faults, elapsed));
            } else next(w);
        };
        w.worker.postMessage({ type: "init", spec, archUrl });
    }

    return { promise, cancel: () => fail(new Error("stopped")) };
}
