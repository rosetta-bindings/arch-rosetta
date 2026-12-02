// =============================================================================
//  Superposition — React UI (the counterpart of builder.py + viewer.py)
//
//  "1 Build"   faults, BCs, material, loadings, grids, solver; *Compute* runs the
//              n basis simulations with the arch wasm module (worker pool).
//  "2 Explore" remote orientation / ratio / magnitudes, fault pressures, thermal
//              field: every change is a weighted sum of the stored bases, a few
//              milliseconds, no solve.
//  Projects are the .npz files of ../superposition (open / save both ways).
// =============================================================================
/* global SupCore, vtk */
import React, { useState, useEffect, useMemo, useRef, useCallback } from "react";
import { createRoot } from "react-dom/client";
import htm from "htm";
import { Scene, COLORMAPS, cmapColor, lutColor, FAULT_COLORS } from "./scene.js";
import { loadProjectNpz, saveProjectNpz } from "./npz.js";
import { runCompute } from "./compute.js";

const html = htm.bind(React.createElement);
const C = SupCore;
const BC_TYPES = ["free", "fixed"];
const SOLVERS = ["seidel", "jacobi", "gmres"];
const SIGNED_FAULT = ["Opening (normal)", "Strike slip", "Dip slip"];
const ARCH_URL = new URL(new URLSearchParams(location.search).get("arch") || "../../bindings/wasm/build/arch.js", location.href).href;
const DEMO_NPZ = new URL("../superposition/demo.npz", location.href).href;

// ============================================================================= helpers
const fmt = (v, d = 3) => (Number.isFinite(v) ? (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(d - 1) : +v.toFixed(d) + "") : "—");

function download(blob, name) {
    const a = document.createElement("a");
    a.href = typeof blob === "string" ? blob : URL.createObjectURL(blob);
    a.download = name;
    a.click();
    if (typeof blob !== "string") setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function pickFile(accept) {
    return new Promise((resolve) => {
        const input = document.createElement("input");
        input.type = "file";
        input.accept = accept;
        input.onchange = () => resolve(input.files[0] || null);
        input.click();
    });
}

const stem = (name) => name.replace(/\.[^.]+$/, "");

/** vtk.js reader output -> {V, T} (polygons fan-triangulated, duplicated points merged) */
function polydataToMesh(pd) {
    const V = pd.getPoints().getData(), cells = pd.getPolys().getData(), T = [];
    for (let i = 0; i < cells.length;) {
        const n = cells[i];
        for (let k = 1; k + 1 < n; ++k) T.push(cells[i + 1], cells[i + 1 + k], cells[i + 2 + k]);
        i += n + 1;
    }
    return C.weldMesh(V, T);
}

/** A mesh file -> [{name, V, T}] */
async function readMeshFile(file) {
    const ext = file.name.toLowerCase().split(".").pop();
    if (ext === "ts" || ext === "tsurf" || ext === "gocad") return C.readTSurf(await file.text());
    if (ext === "obj") return [{ name: stem(file.name), ...C.readOBJ(await file.text()) }];
    const reader = { stl: vtk.IO.Geometry.vtkSTLReader, ply: vtk.IO.Geometry.vtkPLYReader, vtp: vtk.IO.XML.vtkXMLPolyDataReader }[ext];
    if (!reader) throw new Error(`unsupported mesh format '.${ext}'`);
    const r = reader.newInstance();
    r.parseAsArrayBuffer(await file.arrayBuffer());
    return [{ name: stem(file.name), ...polydataToMesh(r.getOutputData()) }];
}

const emptySpec = () => ({
    name: "model", material: { young: 30e9, poisson: 0.25, density: 2700 }, half_space: true, faults: [],
    loads: { remote_gradient: true, remote_uniform: false, pressure_uniform: true, pressure_gradient: false, thermal: false },
    grids: [], solver: { name: "seidel", eps: 1e-9, maxIter: 1000 },
});

function defaultDisplay(prj) {
    const visible = {};
    prj.grids.forEach((g) => (visible[g.name] = true));
    const common = { auto: true, symmetric: false, vmin: 0, vmax: 1 };
    return {
        fault: { ...common, show: true, edges: false, field: "Shear slip |s|", cmap: "Viridis", clip: 0, levels: 10, bands: true, lines: true, smooth: true },
        plane: { ...common, field: C.GRID_FIELDS[0], cmap: "Cool to warm", clip: 2, levels: 15, bands: true, lines: true, showSurface: true },
        volume: { ...common, field: C.GRID_FIELDS[0], cmap: "Cool to warm", clip: 2, levels: 4, mode: "Volume", opacityMode: "V-shape", opacity: 0.3, isoOpacity: 0.5 },
        visible,
    };
}

function defaultParams(prj) {
    const p = C.defaultParams(prj.spec);
    for (const f of C.pressureFaults(prj)) p.pressure[f.name] = { p0: 0, pg: 0 };
    return p;
}

/** Auto (percentiles, maybe symmetric) or manual range of one display group. */
function groupRange(c, arrays) {
    if (!c.auto) return [c.vmin, c.vmax];
    const n = arrays.reduce((s, a) => s + a.length, 0), all = new Float64Array(n || 1);
    let o = 0;
    for (const a of arrays) { all.set(a, o); o += a.length; }
    let [lo, hi] = C.robustRange(all, c.clip);
    if (c.symmetric) { const m = Math.max(Math.abs(lo), Math.abs(hi)); lo = -m; hi = m; }
    return [lo, hi];
}

/** n bands -> the n-1 inner boundaries (contour lines between colour bands) */
const bandLevels = (n, lo, hi) => (n > 1 ? Array.from({ length: n - 1 }, (_, i) => lo + ((hi - lo) * (i + 1)) / n) : [0.5 * (lo + hi)]);
const isoLevels = (n, lo, hi) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * (i + 1)) / (n + 1));

// ============================================================================= small widgets
function Section({ title, children, open = true, level = 1, right }) {
    const [o, setO] = useState(open);
    return html`<section className=${"sec lvl" + level}>
        <header onClick=${() => setO(!o)}><span className="chev">${o ? "▾" : "▸"}</span>${title}${right ? html`<span className="sec-right">${right}</span>` : null}</header>
        ${o ? html`<div className="sec-body">${children}</div>` : null}
    </section>`;
}

function Num({ value, onChange, step = 1, min, max, unit, width, disabled, int }) {
    const [text, setText] = useState(String(value));
    useEffect(() => { if (+text !== value) setText(Number.isFinite(value) ? String(+value.toPrecision(10)) : ""); }, [value]);
    const commit = (t) => {
        let v = int ? parseInt(t, 10) : parseFloat(t);
        if (!Number.isFinite(v)) return;
        if (min !== undefined) v = Math.max(min, v);
        if (max !== undefined) v = Math.min(max, v);
        onChange(v);
    };
    return html`<span className="num">
        <input type="number" value=${text} step=${step} min=${min} max=${max} disabled=${disabled} style=${width ? { width } : null}
            onChange=${(e) => { setText(e.target.value); commit(e.target.value); }}
            onBlur=${() => setText(String(value))} />
        ${unit ? html`<span className="unit">${unit}</span>` : null}
    </span>`;
}

const Select = ({ value, options, onChange, disabled }) => html`<select value=${value} disabled=${disabled} onChange=${(e) => onChange(e.target.value)}>
    ${options.map((o) => html`<option key=${o} value=${o}>${o}</option>`)}</select>`;

const Check = ({ label, value, onChange, title, disabled }) => html`<label className="check" title=${title}>
    <input type="checkbox" checked=${!!value} disabled=${disabled} onChange=${(e) => onChange(e.target.checked)} />${label}</label>`;

const Row = ({ label, children, title }) => html`<div className="row" title=${title}><label>${label}</label><div className="ctl">${children}</div></div>`;

function ParamSlider({ label, value, min, max, step, unit, onChange, title, decimals = 2 }) {
    return html`<div className="param" title=${title}>
        <div className="param-label">${label}</div>
        <div className="param-ctl">
            <input type="range" min=${min} max=${max} step=${step} value=${value} onChange=${(e) => onChange(+e.target.value)} />
            <${Num} value=${+value.toFixed(decimals)} step=${step} onChange=${onChange} unit=${unit} width="72px" />
        </div>
    </div>`;
}

function ColorBar({ title, lut }) {
    const n = lut.bands || 32;
    const stops = [];
    for (let i = 0; i < n; ++i) {
        const c = lut.bands ? cmapColor(lut.name, (i + 0.5) / n) : cmapColor(lut.name, i / (n - 1));
        const css = `rgb(${c.map((x) => Math.round(255 * x)).join(",")})`;
        if (lut.bands) stops.push(`${css} ${(100 * i) / n}%`, `${css} ${(100 * (i + 1)) / n}%`);
        else stops.push(`${css} ${(100 * i) / (n - 1)}%`);
    }
    const ticks = [1, 0.75, 0.5, 0.25, 0].map((t) => lut.lo + t * (lut.hi - lut.lo));
    return html`<div className="cbar">
        <div className="cbar-title">${title}</div>
        <div className="cbar-body">
            <div className="cbar-grad" style=${{ background: `linear-gradient(to top, ${stops.join(",")})` }}></div>
            <div className="cbar-ticks">${ticks.map((t, i) => html`<span key=${i}>${fmt(t, 3)}</span>`)}</div>
        </div>
    </div>`;
}

// ============================================================================= builder
const FAULT_FIELDS_FORM = [
    ["center", 0, "Center x (E)", "m"], ["center", 1, "Center y (N)", "m"], ["strike", null, "Strike (from N, cw)", "°"],
    ["dip", null, "Dip (to the right)", "°"], ["length", null, "Length along strike", "m"], ["top", null, "Top z", "m"],
    ["bottom", null, "Bottom z", "m"], ["bend_strike", null, "Curvature along strike", "m"], ["bend_dip", null, "Curvature down dip", "m"],
    ["h", null, "Element size", "m"],
];

function FaultForm({ entry, onSave, onCancel }) {
    const [f, setF] = useState(() => structuredClone(entry));
    const s = f.surface;
    const set = (k, i, v) => setF((o) => {
        const n = structuredClone(o);
        if (i === null) n.surface[k] = v; else n.surface[k][i] = v;
        return n;
    });
    let ntri = 0;
    try { ntri = C.parametricFault(s).T.length / 3; } catch { /* invalid */ }
    return html`<div className="form">
        <${Row} label="Name"><input value=${f.name} onChange=${(e) => setF({ ...f, name: e.target.value })} /></${Row}>
        <${Row} label="Tipline"><${Select} value=${s.tipline} options=${["ellipse", "rectangle"]} onChange=${(v) => set("tipline", null, v)} /></${Row}>
        ${FAULT_FIELDS_FORM.map(([k, i, label, unit]) => html`<${Row} key=${k + i} label=${label}
            title=${k === "bend_strike" ? "Sagitta of the curvature along strike (fault curved in map view)" : k === "bend_dip" ? "Sagitta of the curvature down dip (> 0: listric)" : ""}>
            <${Num} value=${i === null ? s[k] : s[k][i]} unit=${unit} step=${k === "strike" || k === "dip" ? 5 : 100}
                onChange=${(v) => set(k, i, v)} /></${Row}>`)}
        <div className="hint">${ntri} triangles</div>
        <div className="buttons">
            <button className="primary" onClick=${() => {
                const n = structuredClone(f);
                const [t, b] = [n.surface.top, n.surface.bottom];
                n.surface.top = Math.min(0, Math.max(t, b)); n.surface.bottom = Math.min(t, b);
                n.surface.dip = Math.min(90, Math.max(1, n.surface.dip));
                onSave(n);
            }}>OK</button>
            <button onClick=${onCancel}>Cancel</button>
        </div>
    </div>`;
}

function FaultsTab({ spec, setSpec, geoms, log }) {
    const [editing, setEditing] = useState(null); // index, or "new"
    const faults = spec.faults;
    const update = (i, patch) => setSpec((s) => ({ ...s, faults: s.faults.map((f, j) => (j === i ? { ...f, ...patch } : f)) }));
    const setBc = (i, ax, v) => setSpec((s) => ({ ...s, faults: s.faults.map((f, j) => (j === i || i === "all" ? { ...f, bc: { ...f.bc, [ax]: v } } : f)) }));
    const uniqueName = (base) => { let n = base, k = 1; while (faults.some((f) => f.name === n)) n = `${base}_${k++}`; return n; };

    async function loadMesh() {
        const file = await pickFile(".ts,.tsurf,.gocad,.obj,.stl,.ply,.vtp");
        if (!file) return;
        try {
            const surfaces = await readMeshFile(file);
            setSpec((s) => ({
                ...s, faults: [...s.faults, ...surfaces.map((m) => ({
                    name: uniqueName(m.name), bc: { normal: "free", strike: "free", dip: "free" }, pressure: true,
                    vertices: Array.from(m.V), triangles: Array.from(m.T),
                }))],
            }));
            log(`${file.name}: ${surfaces.length} surface(s), ${surfaces.map((m) => m.T.length / 3).join(" + ")} triangles`);
        } catch (e) { log(`cannot read ${file.name}: ${e.message}`, "error"); }
    }

    const newEntry = () => ({
        name: uniqueName("fault"), bc: { normal: "free", strike: "free", dip: "free" }, pressure: true,
        surface: { center: [0, 0], strike: 0, dip: 60, length: 6000, top: -500, bottom: -5000, h: 400, tipline: "ellipse", bend_strike: 0, bend_dip: 0 },
    });

    return html`<div>
        <table className="table">
            <thead><tr><th></th><th>Name</th><th>Tri.</th><th>Normal</th><th>Strike</th><th>Dip</th><th title="Fluid pressure basis (needs Normal = free)">P</th><th></th></tr></thead>
            <tbody>${faults.map((f, i) => html`<tr key=${i}>
                <td><span className="swatch" style=${{ background: `rgb(${FAULT_COLORS[i % FAULT_COLORS.length].map((x) => 255 * x).join(",")})` }}></span></td>
                <td><input className="name" value=${f.name} onChange=${(e) => update(i, { name: e.target.value })} /></td>
                <td className="numcell">${geoms[i] ? geoms[i].T.length / 3 : "?"}</td>
                ${C.AXES.map((ax) => html`<td key=${ax}><${Select} value=${f.bc[ax]} options=${BC_TYPES} onChange=${(v) => setBc(i, ax, v)} /></td>`)}
                <td><input type="checkbox" checked=${!!f.pressure} disabled=${f.bc.normal !== "free"} title=${f.bc.normal !== "free" ? "needs Normal = free" : ""}
                    onChange=${(e) => update(i, { pressure: e.target.checked })} /></td>
                <td className="actions">
                    ${f.surface ? html`<button className="icon" title="Edit" onClick=${() => setEditing(i)}>✎</button>` : null}
                    <button className="icon" title="Remove" onClick=${() => setSpec((s) => ({ ...s, faults: s.faults.filter((_, j) => j !== i) }))}>✕</button>
                </td>
            </tr>`)}</tbody>
        </table>
        ${faults.length ? html`<div className="setall">Set all:
            ${C.AXES.map((ax) => html`<span key=${ax}>${ax} <select value="" onChange=${(e) => e.target.value && setBc("all", ax, e.target.value)}>
                <option value="">—</option>${BC_TYPES.map((t) => html`<option key=${t}>${t}</option>`)}</select></span>`)}
        </div>` : null}
        <div className="buttons">
            <button onClick=${() => setEditing("new")}>Add fault…</button>
            <button onClick=${loadMesh} title="Gocad TSurf, OBJ, STL, PLY, VTP">Load mesh…</button>
        </div>
        ${editing !== null ? html`<${FaultForm} key=${editing} entry=${editing === "new" ? newEntry() : faults[editing]}
            onCancel=${() => setEditing(null)}
            onSave=${(f) => { setSpec((s) => ({ ...s, faults: editing === "new" ? [...s.faults, f] : s.faults.map((g, j) => (j === editing ? f : g)) })); setEditing(null); }} />` : null}
        <p className="note">BCs must stay <b>linear</b> for superposition to be exact: each axis is either traction-free (<i>free</i>)
            or displacement-fixed (<i>fixed</i>), no friction. A fluid pressure is a normal traction: it requires <i>Normal = free</i>.
            Beware that a free normal axis lets compressive loads interpenetrate the fault walls.</p>
    </div>`;
}

function MaterialTab({ spec, setSpec }) {
    const m = spec.material, set = (k, v) => setSpec((s) => ({ ...s, material: { ...s.material, [k]: v } }));
    return html`<div>
        <${Row} label="Young modulus"><${Num} value=${m.young / 1e9} unit="GPa" min=${0.001} onChange=${(v) => set("young", v * 1e9)} /></${Row}>
        <${Row} label="Poisson ratio"><${Num} value=${m.poisson} step=${0.01} min=${0} max=${0.499} onChange=${(v) => set("poisson", v)} /></${Row}>
        <${Row} label="Density"><${Num} value=${m.density} unit="kg/m³" step=${50} min=${1} onChange=${(v) => set("density", v)} /></${Row}>
        <${Check} label="Half-space (free surface at z = 0)" value=${spec.half_space !== false} onChange=${(v) => setSpec((s) => ({ ...s, half_space: v }))} />
        <p className="note">E and ν are frozen in the project (the BEM response depends on them). The density is only the default
            of the lithostatic gradient: it can be changed in the explorer, as can the thermal expansion coefficient.</p>
    </div>`;
}

const LOADS = [
    ["remote_gradient", "Andersonian remote, gradient with depth (4 simulations)", "σij = z·Sij for xx, xy, yy, zz. Gives θ, R̄, ρ and the differential gradient in the explorer."],
    ["remote_uniform", "Andersonian remote, uniform (4 simulations)", "σij = constant for xx, xy, yy, zz. Same θ and R̄, its own magnitudes."],
    ["pressure_uniform", "Fault pressure, uniform (1 simulation per pressurized fault)", "Unit normal traction (opening) on one fault at a time."],
    ["pressure_gradient", "Fault pressure, gradient with depth (1 simulation per pressurized fault)", "Normal traction = depth (1 Pa/m), e.g. hydrostatic pressure."],
    ["thermal", "Thermal field T(z) = T0 + G·depth (2 simulations)", "arch.TemperatureField: a uniform and a gradient part; α and the reference temperature are set in the explorer."],
];

function LoadingTab({ spec, setSpec }) {
    const bases = C.basisList(spec);
    return html`<div>
        ${LOADS.map(([k, label, tip]) => html`<${Check} key=${k} label=${label} title=${tip} value=${spec.loads[k]}
            onChange=${(v) => setSpec((s) => ({ ...s, loads: { ...s.loads, [k]: v } }))} />`)}
        <div className="hint"><b>${bases.length}</b> simulations</div>
        <div className="chips">${bases.map((b) => html`<span key=${b.name} className="chip">${b.name}</span>`)}</div>
    </div>`;
}

const GRID_FORM = {
    hplane: [["z", "z"], ["xmin", "x min"], ["xmax", "x max"], ["ymin", "y min"], ["ymax", "y max"], ["nx", "nx", 1], ["ny", "ny", 1]],
    vplane: [["x1", "x start"], ["y1", "y start"], ["x2", "x end"], ["y2", "y end"], ["zmin", "z min"], ["zmax", "z max"], ["nu", "n along", 1], ["nz", "n vertical", 1]],
    volume: [...["x min", "x max", "y min", "y max", "z min", "z max"].map((l, i) => [["bounds", i], l]), ...["nx", "ny", "nz"].map((l, i) => [["dims", i], l, 1])],
};
const GRID_TYPES = { hplane: "Horizontal plane", vplane: "Vertical section", volume: "3D volume" };

function GridForm({ grid, onSave, onCancel }) {
    const [g, setG] = useState(() => structuredClone(grid));
    const get = (k) => (Array.isArray(k) ? g[k[0]][k[1]] : g[k]);
    const set = (k, v) => setG((o) => { const n = structuredClone(o); if (Array.isArray(k)) n[k[0]][k[1]] = v; else n[k] = v; return n; });
    return html`<div className="form">
        <div className="form-title">${GRID_TYPES[g.type]}</div>
        <${Row} label="Name"><input value=${g.name} onChange=${(e) => setG({ ...g, name: e.target.value })} /></${Row}>
        ${GRID_FORM[g.type].map(([k, label, isInt]) => html`<${Row} key=${String(k)} label=${label}>
            <${Num} value=${get(k)} int=${!!isInt} min=${isInt ? 2 : undefined} step=${isInt ? 1 : 100} unit=${isInt ? "" : "m"} onChange=${(v) => set(k, v)} /></${Row}>`)}
        <div className="hint">${C.gridNPoints(g).toLocaleString()} points</div>
        <div className="buttons"><button className="primary" onClick=${() => onSave(g)}>OK</button><button onClick=${onCancel}>Cancel</button></div>
    </div>`;
}

function GridsTab({ spec, setSpec, geoms }) {
    const [editing, setEditing] = useState(null); // {index, grid}
    function newGrid(type) {
        let b = [-5000, 5000, -5000, 5000, -5000, -500];
        const V = geoms.flatMap((g) => Array.from(g.V));
        if (V.length) {
            b = [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity];
            for (let i = 0; i < V.length; i += 3) for (let k = 0; k < 3; ++k) { b[2 * k] = Math.min(b[2 * k], V[i + k]); b[2 * k + 1] = Math.max(b[2 * k + 1], V[i + k]); }
        }
        const r = (x) => Math.round(x / 100) * 100;
        const mx = 0.5 * Math.max(b[1] - b[0], b[3] - b[2]) + 2000, cx = r(0.5 * (b[0] + b[1])), cy = r(0.5 * (b[2] + b[3]));
        const zb = r(Math.min(b[4] * 1.5, -1000)), zm = r(0.5 * (b[4] + b[5]));
        const name = `${type}${spec.grids.filter((g) => g.type === type).length + 1}`;
        if (type === "hplane") return { name, type, z: zm, xmin: r(cx - mx), xmax: r(cx + mx), ymin: r(cy - mx), ymax: r(cy + mx), nx: 61, ny: 61 };
        if (type === "vplane") return { name, type, x1: r(cx - mx), y1: cy, x2: r(cx + mx), y2: cy, zmin: zb, zmax: 0, nu: 61, nz: 31 };
        return { name, type, bounds: [r(cx - mx), r(cx + mx), r(cy - mx), r(cy + mx), zb, -100], dims: [31, 31, 16] };
    }
    return html`<div>
        <table className="table">
            <thead><tr><th>Name</th><th>Type</th><th>Points</th><th></th></tr></thead>
            <tbody>${spec.grids.map((g, i) => html`<tr key=${i} onDoubleClick=${() => setEditing({ index: i, grid: g })}>
                <td>${g.name}</td><td>${g.type}</td><td className="numcell">${C.gridNPoints(g).toLocaleString()}</td>
                <td className="actions"><button className="icon" title="Edit" onClick=${() => setEditing({ index: i, grid: g })}>✎</button>
                    <button className="icon" title="Remove" onClick=${() => setSpec((s) => ({ ...s, grids: s.grids.filter((_, j) => j !== i) }))}>✕</button></td>
            </tr>`)}</tbody>
        </table>
        <div className="buttons">${Object.entries(GRID_TYPES).map(([t, label]) => html`<button key=${t} onClick=${() => setEditing({ index: -1, grid: newGrid(t) })}>+ ${label}</button>`)}</div>
        ${editing ? html`<${GridForm} key=${editing.index + editing.grid.name} grid=${editing.grid} onCancel=${() => setEditing(null)}
            onSave=${(g) => { setSpec((s) => ({ ...s, grids: editing.index < 0 ? [...s.grids, g] : s.grids.map((x, j) => (j === editing.index ? g : x)) })); setEditing(null); }} />` : null}
        <p className="note">Grid fields are <b>total</b> fields (remote + perturbation). In a half-space, points above z = 0 are NaN.
            Post-processing dominates the compute time: roughly proportional to (number of points) × (number of simulations).</p>
    </div>`;
}

function SolverTab({ spec, setSpec, nWorkers, setNWorkers }) {
    const s = spec.solver || {}, set = (k, v) => setSpec((o) => ({ ...o, solver: { ...o.solver, [k]: v } }));
    return html`<div>
        <${Row} label="Solver"><${Select} value=${s.name || "seidel"} options=${SOLVERS} onChange=${(v) => set("name", v)} /></${Row}>
        <${Row} label="Tolerance (eps)"><${Num} value=${s.eps ?? 1e-9} step=${1e-9} onChange=${(v) => set("eps", v)} /></${Row}>
        <${Row} label="Max iterations"><${Num} value=${s.maxIter ?? 1000} int min=${1} onChange=${(v) => set("maxIter", v)} /></${Row}>
        <${Row} label="Workers" title="Web workers, each with its own arch wasm instance"><${Num} value=${nWorkers} int min=${1} max=${64} onChange=${setNWorkers} /></${Row}>
        <p className="note">The wasm module is single-threaded: the simulations and the grid chunks are spread over a pool of
            web workers instead (${navigator.hardwareConcurrency || "?"} logical cores here).</p>
    </div>`;
}

function BuildPanel(props) {
    const [tab, setTab] = useState("Faults");
    const tabs = { Faults: FaultsTab, Material: MaterialTab, Loading: LoadingTab, Grids: GridsTab, Solver: SolverTab };
    const Tab = tabs[tab];
    return html`<div className="panel">
        <nav className="tabs">${Object.keys(tabs).map((t) => html`<button key=${t} className=${t === tab ? "on" : ""} onClick=${() => setTab(t)}>${t}</button>`)}</nav>
        <div className="tab-body"><${Tab} ...${props} /></div>
    </div>`;
}

// ============================================================================= explorer
function ColorControls({ c, set, fields, levelsLabel = "Iso-contour levels", bands = true, signed = [], range }) {
    const u = (k) => (v) => set({ ...c, [k]: v });
    return html`<div>
        <${Row} label="Field"><${Select} value=${c.field} options=${fields} onChange=${(v) => set({ ...c, field: v, symmetric: signed.includes(v) })} /></${Row}>
        <${Row} label="Colour map"><${Select} value=${c.cmap} options=${COLORMAPS} onChange=${u("cmap")} /></${Row}>
        <div className="row2">
            <${Check} label="Automatic range" value=${c.auto} onChange=${(v) => set({ ...c, auto: v, vmin: range[0], vmax: range[1] })} />
            <${Check} label="Symmetric about 0" value=${c.symmetric} disabled=${!c.auto} onChange=${u("symmetric")} />
        </div>
        <${Row} label="Auto range clip" title="Automatic range from the [p, 100-p] percentiles (singular values near fault tips)">
            <${Num} value=${c.clip} step=${0.5} min=${0} max=${20} unit="%" disabled=${!c.auto} onChange=${u("clip")} /></${Row}>
        <${Row} label="Range (min, max)">
            <${Num} value=${c.auto ? +range[0].toPrecision(4) : c.vmin} disabled=${c.auto} width="80px" onChange=${u("vmin")} />
            <${Num} value=${c.auto ? +range[1].toPrecision(4) : c.vmax} disabled=${c.auto} width="80px" onChange=${u("vmax")} /></${Row}>
        <${Row} label=${levelsLabel}><${Num} value=${c.levels} int min=${bands ? 2 : 1} max=${100} onChange=${u("levels")} /></${Row}>
        ${bands ? html`<div className="row2">
            <${Check} label="Discrete colour bands" value=${c.bands} onChange=${u("bands")} />
            <${Check} label="Contour lines" value=${c.lines} onChange=${u("lines")} />
        </div>` : null}
    </div>`;
}

function ExplorePanel({ prj, params, setParams, disp, setDisp, ranges, alpha, info, onReset, scene, openDemo, openProject }) {
    const [link, setLink] = useState(true);
    if (!prj) {
        return html`<div className="panel"><div className="tab-body empty">
            <p>No project yet. Compute one in <b>1 Build</b>, or open a project file (.npz) written by this page or by
               <code>../superposition/builder.py</code>.</p>
            <div className="buttons"><button className="primary" onClick=${openDemo}>Open ../superposition/demo.npz</button>
                <button onClick=${openProject}>Open project…</button></div>
        </div></div>`;
    }
    const kinds = C.kinds(prj), pf = C.pressureFaults(prj), types = new Set(prj.grids.map((g) => g.type));
    const P = (k) => (v) => setParams((p) => ({ ...p, [k]: v }));
    const T = (k, scale = 1) => (v) => setParams((p) => ({ ...p, thermal: { ...p.thermal, [k]: v * scale } }));
    const setPressure = (name, key, v) => setParams((p) => {
        const pr = { ...p.pressure };
        for (const f of pf) if (f.name === name || link) pr[f.name] = { ...(pr[f.name] || { p0: 0, pg: 0 }), [key]: v };
        return { ...p, pressure: pr };
    });
    const D = (k) => (v) => setDisp((d) => ({ ...d, [k]: v }));
    const visibility = (type) => prj.grids.filter((g) => (g.type === "volume") === (type === "volume")).map((g) => html`<${Check} key=${g.name}
        label=${`${g.name}  [${g.type}]`} value=${disp.visible[g.name]} onChange=${(v) => setDisp((d) => ({ ...d, visible: { ...d.visible, [g.name]: v } }))} />`);

    let principal = null;
    if (kinds.has("remote_grad") || kinds.has("remote_uni")) {
        const lines = [];
        if (kinds.has("remote_grad")) {
            const [Sh, SH, Sv] = C.andersonMagnitudes(params.Rbar, (params.rho * C.G_ACC) / 1e3, params.dsg);
            lines.push(html`<div key="g">gradients (MPa/km, compression +): Sh = ${Sh.toFixed(1)}, SH = ${SH.toFixed(1)}, Sv = ${Sv.toFixed(1)}</div>`);
            if (Sh < 0) lines.push(html`<div key="w" className="warn">Sh &lt; 0: horizontal tension</div>`);
        }
        if (kinds.has("remote_uni")) {
            const [Sh, SH, Sv] = C.andersonMagnitudes(params.Rbar, params.uni_v, params.uni_d);
            lines.push(html`<div key="u">uniform (MPa): Sh = ${Sh.toFixed(1)}, SH = ${SH.toFixed(1)}, Sv = ${Sv.toFixed(1)}</div>`);
        }
        principal = html`<div className="small">${lines}</div>`;
    }

    return html`<div className="panel"><div className="tab-body">
        ${principal ? html`<${Section} title="Andersonian remote stress">
            <${ParamSlider} label="θ — azimuth of SHmax (from North, clockwise)" value=${params.theta} min=${0} max=${180} step=${1} unit="°" decimals=${1} onChange=${P("theta")} />
            <${ParamSlider} label="R̄ — stress ratio" value=${params.Rbar} min=${0} max=${3} step=${0.01} title="[0,1] normal, [1,2] strike-slip, [2,3] reverse; R = (S2-S3)/(S1-S3)" onChange=${P("Rbar")} />
            <div className="regime">Regime: <b>${C.regime(params.Rbar)}</b></div>
            ${kinds.has("remote_grad") ? html`
                <${ParamSlider} label="ρ — rock density (Sv = ρ g depth)" value=${params.rho} min=${1000} max=${3500} step=${10} unit="kg/m³" decimals=${0} onChange=${P("rho")} />
                <${ParamSlider} label="Differential stress gradient (S1 − S3)" value=${params.dsg} min=${0} max=${40} step=${0.1} unit="MPa/km" decimals=${1} onChange=${P("dsg")} />` : null}
            ${kinds.has("remote_uni") ? html`
                <${ParamSlider} label="Uniform part: vertical stress Sv0" value=${params.uni_v} min=${0} max=${300} step=${0.5} unit="MPa" decimals=${1} onChange=${P("uni_v")} />
                <${ParamSlider} label="Uniform part: differential stress (S1 − S3)" value=${params.uni_d} min=${0} max=${300} step=${0.5} unit="MPa" decimals=${1} onChange=${P("uni_d")} />` : null}
            ${principal}
        </${Section}>` : null}

        ${pf.length ? html`<${Section} title="Fluid pressure in the faults">
            <${Check} label="Same pressure in every fault" value=${link} onChange=${setLink} />
            ${pf.map((f) => html`<div key=${f.name}>
                ${f.uni ? html`<${ParamSlider} label=${`${f.name}: overpressure P0`} value=${params.pressure[f.name]?.p0 ?? 0} min=${-50} max=${150} step=${0.1} unit="MPa" decimals=${1}
                    onChange=${(v) => setPressure(f.name, "p0", v)} />` : null}
                ${f.grad ? html`<${ParamSlider} label=${`${f.name}: pressure gradient (hydrostatic ≈ 9.8)`} value=${params.pressure[f.name]?.pg ?? 0} min=${0} max=${30} step=${0.1} unit="MPa/km" decimals=${1}
                    onChange=${(v) => setPressure(f.name, "pg", v)} />` : null}
            </div>`)}
        </${Section}>` : null}

        ${kinds.has("thermal_uni") ? html`<${Section} title="Thermal field  T(z) = T0 + G·depth">
            <${ParamSlider} label="α — thermal expansion" value=${params.thermal.alpha * 1e5} min=${0} max=${5} step=${0.01} unit="×1e-5 /°C" onChange=${T("alpha", 1e-5)} />
            <${ParamSlider} label="T0 — surface temperature" value=${params.thermal.t_surf} min=${-20} max=${100} step=${0.5} unit="°C" decimals=${1} onChange=${T("t_surf")} />
            <${ParamSlider} label="Reference (stress-free) temperature" value=${params.thermal.t_ref} min=${-20} max=${400} step=${0.5} unit="°C" decimals=${1} onChange=${T("t_ref")} />
            <${ParamSlider} label="G — geothermal gradient" value=${params.thermal.grad} min=${0} max=${100} step=${0.5} unit="°C/km" decimals=${1} onChange=${T("grad")} />
            <div className="small">Constrained thermal stress σ = −E α (T − Tref) / (1 − 2ν) · I</div>
        </${Section}>` : null}

        <${Section} title="Display">
            <${Section} title="Faults" level=${2}>
                <div className="row2"><${Check} label="Show faults" value=${disp.fault.show} onChange=${(v) => D("fault")({ ...disp.fault, show: v })} />
                    <${Check} label="Mesh edges" value=${disp.fault.edges} onChange=${(v) => D("fault")({ ...disp.fault, edges: v })} /></div>
                <${ColorControls} c=${disp.fault} set=${D("fault")} fields=${C.FAULT_FIELDS} signed=${SIGNED_FAULT} range=${ranges.fault} />
                <${Check} label="Smooth (interpolated at the vertices)" value=${disp.fault.smooth} onChange=${(v) => D("fault")({ ...disp.fault, smooth: v })} />
            </${Section}>
            ${types.has("hplane") || types.has("vplane") ? html`<${Section} title="Planar grids" level=${2}>
                <${ColorControls} c=${disp.plane} set=${D("plane")} fields=${C.GRID_FIELDS} range=${ranges.plane} />
                <${Check} label="Coloured planes" value=${disp.plane.showSurface} onChange=${(v) => D("plane")({ ...disp.plane, showSurface: v })} />
                ${visibility("plane")}
            </${Section}>` : null}
            ${types.has("volume") ? html`<${Section} title="Volume grids" level=${2}>
                <${ColorControls} c=${disp.volume} set=${D("volume")} fields=${C.GRID_FIELDS} levelsLabel="Iso-surfaces" bands=${false} range=${ranges.volume} />
                <${Row} label="Show"><${Select} value=${disp.volume.mode} options=${["Volume", "Iso-surfaces", "Volume + Iso-surfaces", "Outline only"]}
                    onChange=${(v) => D("volume")({ ...disp.volume, mode: v })} /></${Row}>
                <${Row} label="Volume opacity"><${Select} value=${disp.volume.opacityMode} options=${["V-shape", "Ramp up", "Ramp down", "Uniform"]}
                    onChange=${(v) => D("volume")({ ...disp.volume, opacityMode: v })} /></${Row}>
                <${Row} label="Max opacity"><${Num} value=${disp.volume.opacity} step=${0.05} min=${0} max=${1} onChange=${(v) => D("volume")({ ...disp.volume, opacity: v })} /></${Row}>
                <${Row} label="Iso-surface opacity"><${Num} value=${disp.volume.isoOpacity} step=${0.05} min=${0.05} max=${1} onChange=${(v) => D("volume")({ ...disp.volume, isoOpacity: v })} /></${Row}>
                ${visibility("volume")}
            </${Section}>` : null}
        </${Section}>

        <div className="buttons">
            <button onClick=${onReset}>Reset parameters</button>
            <button onClick=${() => scene.resetCamera()}>Reset camera</button>
            <button onClick=${() => scene.view("top")}>Top</button>
            <button onClick=${() => scene.view("south")}>South</button>
            <button onClick=${() => scene.view("east")}>East</button>
        </div>

        <${Section} title="Weights α and field ranges" open=${false}>
            <pre className="info">${prj.bases.map((b, k) => `${b.name.padEnd(14)} ${alpha[k].toExponential(5).padStart(13)}`).join("\n")}
${"\n"}${info}</pre>
        </${Section}>
    </div></div>`;
}

// ============================================================================= app
function App() {
    const [mode, setMode] = useState("build");
    const [spec, setSpec] = useState(C.demoSpec);
    const [prj, setPrj] = useState(null);
    const [params, setParams] = useState(null);
    const [disp, setDisp] = useState(null);
    const [nWorkers, setNWorkers] = useState(navigator.hardwareConcurrency || 4);
    const [job, setJob] = useState(null); // {progress, cancel}
    const [logLines, setLogLines] = useState([]);
    const [busy, setBusy] = useState(null);
    const viewRef = useRef(null);
    const [scene, setScene] = useState(null);

    const log = useCallback((msg, kind = "") => setLogLines((l) => [...l.slice(-2000), { t: new Date().toLocaleTimeString(), msg, kind }]), []);

    useEffect(() => {
        const s = new Scene(viewRef.current);
        setScene(s);
        return () => s.dispose();
    }, []);

    // ---------------------------------------------------------------- builder preview
    const geoms = useMemo(() => spec.faults.map((f) => { try { return C.faultGeometry(f); } catch { return { V: new Float64Array(0), T: new Int32Array(0) }; } }), [spec.faults]);
    useEffect(() => { if (scene && mode === "build") scene.showPreview(spec, geoms); }, [scene, mode, spec, geoms]);

    // ---------------------------------------------------------------- project
    const openProject = useCallback((p, label) => {
        setPrj(p);
        setParams(defaultParams(p));
        setDisp(defaultDisplay(p));
        setMode("explore");
        log(`${label}: ${p.bases.length} bases, ${p.ntot} triangles, ${p.grids.map((g) => `${g.name} (${g.n})`).join(", ")}` +
            (p.meta.elapsed ? `, computed in ${p.meta.elapsed.toFixed(1)} s` : ""));
    }, [log]);

    useEffect(() => { if (scene && mode === "explore" && prj) scene.showProject(prj); }, [scene, mode, prj]);

    const sup = useMemo(() => {
        if (!prj || !params) return null;
        const t0 = performance.now();
        const alpha = C.alphaFromParams(prj.bases, prj.faults, params);
        const r = C.superpose(prj, alpha);
        return { alpha, ...r, ms: performance.now() - t0 };
    }, [prj, params]);

    const fields = useMemo(() => {
        if (!sup || !disp) return null;
        const t0 = performance.now();
        const fault = C.faultField(disp.fault.field, sup.fb);
        const grid = {};
        prj.grids.forEach((g, i) => {
            const c = g.type === "volume" ? disp.volume : disp.plane;
            grid[g.name] = C.gridField(c.field, sup.grids[i].displ, sup.grids[i].stress);
        });
        return { fault, grid, ms: performance.now() - t0 };
    }, [sup, disp?.fault.field, disp?.plane.field, disp?.volume.field]);

    const ranges = useMemo(() => {
        if (!fields) return null;
        const group = (type) => {
            const gs = prj.grids.filter((g) => (g.type === "volume") === (type === "volume"));
            const vis = gs.filter((g) => disp.visible[g.name]);
            return groupRange(disp[type], (vis.length ? vis : gs).map((g) => fields.grid[g.name]));
        };
        return { fault: groupRange(disp.fault, [fields.fault]), plane: group("plane"), volume: group("volume") };
    }, [fields, disp]);

    const luts = useMemo(() => ranges && {
        fault: { name: disp.fault.cmap, lo: ranges.fault[0], hi: ranges.fault[1], bands: disp.fault.bands ? disp.fault.levels : 0 },
        plane: { name: disp.plane.cmap, lo: ranges.plane[0], hi: ranges.plane[1], bands: disp.plane.bands ? disp.plane.levels : 0 },
        volume: { name: disp.volume.cmap, lo: ranges.volume[0], hi: ranges.volume[1], bands: 0 },
    }, [ranges, disp]);

    useEffect(() => {
        if (!scene || mode !== "explore" || !fields || !luts) return;
        const fix = ([lo, hi]) => (hi > lo ? [lo, hi] : [lo, lo + Math.max(Math.abs(lo) * 1e-6, 1e-12)]);
        for (const k of ["fault", "plane", "volume"]) [luts[k].lo, luts[k].hi] = fix([luts[k].lo, luts[k].hi]);
        scene.update({
            fault: { ...disp.fault, values: fields.fault, lut: luts.fault, levels: bandLevels(disp.fault.levels, luts.fault.lo, luts.fault.hi) },
            planes: { ...disp.plane, values: fields.grid, visible: disp.visible, lut: luts.plane, levels: bandLevels(disp.plane.levels, luts.plane.lo, luts.plane.hi) },
            volumes: { ...disp.volume, values: fields.grid, visible: disp.visible, lut: luts.volume, levels: isoLevels(disp.volume.levels, luts.volume.lo, luts.volume.hi) },
        });
    }, [scene, mode, fields, luts]);

    const info = useMemo(() => {
        if (!fields) return "";
        const mm = (v) => { let lo = Infinity, hi = -Infinity; for (const x of v) if (Number.isFinite(x)) { lo = Math.min(lo, x); hi = Math.max(hi, x); } return [lo, hi]; };
        const lines = prj.grids.map((g) => {
            const c = g.type === "volume" ? disp.volume : disp.plane, [lo, hi] = mm(fields.grid[g.name]);
            return `${g.name.slice(0, 14).padEnd(14)} ${c.field.slice(0, 10)}: ${fmt(lo, 4)} … ${fmt(hi, 4)} ${C.fieldUnit(c.field)}`;
        });
        const [lo, hi] = mm(fields.fault);
        lines.push(`${"faults".padEnd(14)} ${disp.fault.field.slice(0, 10)}: ${fmt(lo, 4)} … ${fmt(hi, 4)} m`, "",
                   `superposition ${sup.ms.toFixed(1)} ms, derived fields ${fields.ms.toFixed(1)} ms`);
        return lines.join("\n");
    }, [fields]);

    // ---------------------------------------------------------------- compute
    const warnings = useMemo(() => C.validateSpec(spec), [spec]);
    const fatal = warnings.filter((w) => w.startsWith("no "));

    function compute() {
        setLogLines([]);
        warnings.forEach((w) => log(w, "warn"));
        const run = runCompute(spec, {
            nWorkers, archUrl: ARCH_URL, onLog: log,
            onProgress: (p) => setJob((j) => j && { ...j, progress: p }),
        });
        setJob({ progress: 0, cancel: run.cancel });
        run.promise
            .then((p) => { setJob(null); openProject(p, `computed '${spec.name || "model"}'`); })
            .catch((e) => { setJob(null); log(e.message === "stopped" ? "stopped" : `error: ${e.message}`, "error"); });
    }

    // ---------------------------------------------------------------- files
    async function withBusy(label, fn) {
        setBusy(label);
        try { await fn(); } catch (e) { log(`${label}: ${e.message}`, "error"); } finally { setBusy(null); }
    }
    const openNpzFile = async (file) => withBusy(`reading ${file.name}`, async () => openProject(await loadProjectNpz(await file.arrayBuffer()), file.name));
    const openDemo = () => withBusy("demo.npz", async () => {
        const r = await fetch(DEMO_NPZ);
        if (!r.ok) throw new Error(`${DEMO_NPZ}: HTTP ${r.status} (serve the repository root, see README)`);
        openProject(await loadProjectNpz(await r.arrayBuffer()), "demo.npz");
    });
    const openSpecFile = async (file) => withBusy(`reading ${file.name}`, async () => {
        const s = JSON.parse(await file.text());
        setSpec({ ...emptySpec(), ...s, loads: { ...emptySpec().loads, ...s.loads } });
        setMode("build");
        log(`${file.name}: ${s.faults.length} faults, ${(s.grids || []).length} grids`);
    });
    async function openAny(file) {
        if (!file) return;
        const ext = file.name.toLowerCase().split(".").pop();
        if (ext === "npz") return openNpzFile(file);
        if (ext === "json") {
            const j = JSON.parse(await file.text());
            if (j.params) return loadParams(j);
            return openSpecFile(file);
        }
        log(`${file.name}: drop a project (.npz), a definition (.json) or parameters (.json)`, "warn");
    }
    function loadParams(j) {
        if (!prj) return;
        const base = defaultParams(prj), p = j.params;
        setParams({ ...base, ...p, thermal: { ...base.thermal, ...p.thermal }, pressure: { ...base.pressure, ...p.pressure } });
    }
    const saveParams = () => download(new Blob([JSON.stringify({ params, alpha: Array.from(sup.alpha), bases: prj.bases.map((b) => b.name) }, null, 2)]), "params.json");
    const saveSpec = () => download(new Blob([JSON.stringify(spec, null, 2)]), `${spec.name || "model"}.spec.json`);
    const saveProject = () => download(saveProjectNpz(prj), `${prj.spec.name || "project"}.npz`);
    const screenshot = async () => download(await scene.screenshot(), "view.png");

    // ---------------------------------------------------------------- overlay
    const overlay = [];
    if (mode === "explore" && prj && params) {
        const kinds = C.kinds(prj);
        if (kinds.has("remote_grad") || kinds.has("remote_uni")) overlay.push(`θ = ${params.theta.toFixed(0)}°   R̄ = ${params.Rbar.toFixed(2)} (${C.regime(params.Rbar)})`);
        if (kinds.has("thermal_uni")) {
            const th = params.thermal;
            overlay.push(`T = ${th.t_surf.toFixed(0)} °C + ${th.grad.toFixed(0)} °C/km × depth, Tref = ${th.t_ref.toFixed(0)} °C, α = ${th.alpha.toExponential(2)}`);
        }
        const pv = Object.values(params.pressure).map((v) => v.p0);
        if (pv.length) {
            const lo = Math.min(...pv), hi = Math.max(...pv);
            overlay.push(lo !== hi ? `P0 = ${lo.toFixed(1)}…${hi.toFixed(1)} MPa` : `P0 = ${lo.toFixed(1)} MPa`);
        }
    }
    const bars = [];
    if (mode === "explore" && luts) {
        const unit = (f) => `${f.split(" (")[0]} (${C.fieldUnit(f)})`;
        if (disp.fault.show) bars.push(html`<${ColorBar} key="f" title=${`${disp.fault.field.split(" (")[0]} (m)`} lut=${luts.fault} />`);
        const vis = (vol) => prj.grids.some((g) => (g.type === "volume") === vol && disp.visible[g.name]);
        if (vis(false)) bars.push(html`<${ColorBar} key="p" title=${unit(disp.plane.field)} lut=${luts.plane} />`);
        if (vis(true) && disp.volume.mode !== "Outline only") bars.push(html`<${ColorBar} key="v" title=${unit(disp.volume.field)} lut=${luts.volume} />`);
    }

    const nb = C.basisList(spec).length, npts = (spec.grids || []).reduce((s, g) => s + C.gridNPoints(g), 0);

    return html`<div className="app" onDragOver=${(e) => e.preventDefault()} onDrop=${(e) => { e.preventDefault(); openAny(e.dataTransfer.files[0]); }}>
        <header className="top">
            <div className="brand">Arch superposition <span>wasm · React · vtk.js</span></div>
            <nav className="modes">
                <button className=${mode === "build" ? "on" : ""} onClick=${() => setMode("build")}>1 Build</button>
                <button className=${mode === "explore" ? "on" : ""} onClick=${() => setMode("explore")}>2 Explore</button>
            </nav>
            <div className="files">
                ${mode === "build" ? html`
                    <button onClick=${() => { setSpec(C.demoSpec()); log("demo model"); }}>Demo</button>
                    <button onClick=${() => setSpec(emptySpec())}>New</button>
                    <button onClick=${async () => { const f = await pickFile(".json"); if (f) openSpecFile(f); }}>Open definition…</button>
                    <button onClick=${saveSpec}>Save definition</button>` : html`
                    <button onClick=${async () => { const f = await pickFile(".npz"); if (f) openNpzFile(f); }}>Open project…</button>
                    <button disabled=${!prj} onClick=${saveProject}>Save project</button>
                    <button disabled=${!prj} onClick=${async () => { const f = await pickFile(".json"); if (f) loadParams(JSON.parse(await f.text())); }}>Load parameters…</button>
                    <button disabled=${!prj} onClick=${saveParams}>Save parameters</button>
                    <button disabled=${!prj} onClick=${screenshot}>Screenshot</button>`}
            </div>
        </header>
        <main className=${"main " + mode}>
            <aside className="side">
                ${mode === "build"
                    ? html`<${BuildPanel} spec=${spec} setSpec=${setSpec} geoms=${geoms} log=${log} nWorkers=${nWorkers} setNWorkers=${setNWorkers} />`
                    : html`<${ExplorePanel} prj=${prj} params=${params} setParams=${setParams} disp=${disp} setDisp=${setDisp}
                        ranges=${ranges} alpha=${sup?.alpha} info=${info} scene=${scene} openDemo=${openDemo}
                        openProject=${async () => { const f = await pickFile(".npz"); if (f) openNpzFile(f); }}
                        onReset=${() => setParams(defaultParams(prj))} />`}
            </aside>
            <section className="viewport">
                <div className="vtk" ref=${viewRef}></div>
                ${overlay.length ? html`<div className="overlay">${overlay.map((l, i) => html`<div key=${i}>${l}</div>`)}</div>` : null}
                <div className="bars">${bars}</div>
                ${busy ? html`<div className="busy">${busy}…</div>` : null}
            </section>
            ${mode === "build" ? html`<footer className="console">
                <div className="compute-bar">
                    <span className="summary">${spec.faults.length} faults, ${geoms.reduce((s, g) => s + g.T.length / 3, 0)} triangles ·
                        ${nb} simulations · ${npts.toLocaleString()} grid points</span>
                    <div className="progress"><div style=${{ width: `${100 * (job?.progress || 0)}%` }}></div></div>
                    ${job ? html`<button className="danger" onClick=${job.cancel}>Stop</button>`
                          : html`<button className="primary" disabled=${fatal.length > 0} title=${fatal.join(", ")} onClick=${compute}>Compute</button>`}
                    <button disabled=${!prj || !!job} onClick=${() => setMode("explore")}>Explore →</button>
                </div>
                <div className="log">${logLines.map((l, i) => html`<div key=${i} className=${l.kind}><span>${l.t}</span>${l.msg}</div>`)}
                    ${!logLines.length ? html`<div className="muted">${warnings.length ? warnings.join(" · ") : `arch module: ${ARCH_URL}`}</div>` : null}</div>
            </footer>` : null}
        </main>
    </div>`;
}

createRoot(document.getElementById("root")).render(html`<${App} />`);
