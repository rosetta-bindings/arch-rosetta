// =============================================================================
//  Compute worker: one arch wasm instance + one model per worker.
//
//  The page splits the n basis simulations into (basis, chunk of observation
//  points) work units and hands them to a pool of these workers. A worker
//  keeps its last solved basis, so consecutive chunks of the same basis cost
//  only the post-processing.
//
//    page -> {type: "init", spec, archUrl}
//    page <- {type: "ready", ntri, ntot, nbDof, npts}
//    page -> {type: "task", id, k, c0, c1}
//    page <- {type: "done", id, k, c0, burgers | null, displ, stress, tSolve, tEval}
//    page <- {type: "error", message}
// =============================================================================
/* global SupCore, createModule */
importScripts("core.js");

let session = null;
let current = -1; // basis currently solved in this worker's model

self.onmessage = async (ev) => {
    const msg = ev.data;
    try {
        if (msg.type === "init") {
            importScripts(msg.archUrl);
            const wasmUrl = msg.archUrl.replace(/\.js$/, ".wasm");
            const M = await createModule({ locateFile: (p) => (p.endsWith(".wasm") ? wasmUrl : p), print: () => {} });
            session = SupCore.createSession(M, msg.spec);
            self.postMessage({ type: "ready", ntri: session.ntri, ntot: session.ntot, nbDof: session.nbDof,
                               npts: session.layout.owner.length });
        } else if (msg.type === "task") {
            let burgers = null, tSolve = 0;
            if (msg.k !== current) {
                const t0 = performance.now();
                burgers = session.solve(msg.k);
                current = msg.k;
                tSolve = (performance.now() - t0) / 1e3;
            }
            const t1 = performance.now();
            const { displ, stress } = session.evaluate(msg.c0, msg.c1);
            const tEval = (performance.now() - t1) / 1e3;
            const transfer = [displ.buffer, stress.buffer];
            if (burgers) transfer.push(burgers.buffer);
            self.postMessage({ type: "done", id: msg.id, k: msg.k, c0: msg.c0, burgers, displ, stress, tSolve, tEval }, transfer);
        }
    } catch (e) {
        const message = typeof e === "number" ? `wasm exception (pointer ${e})` : (e && e.message) || String(e);
        self.postMessage({ type: "error", message });
    }
};
