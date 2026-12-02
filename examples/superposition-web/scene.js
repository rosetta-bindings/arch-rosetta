// =============================================================================
//  vtk.js scene of the superposition app (the counterpart of ../superposition/scene.py)
//
//  One Scene object owns the render window. The React app calls
//      scene.showPreview(spec)       builder: faults + grid outlines
//      scene.showProject(prj)        viewer: builds the actors of a project
//      scene.update(state)           viewer: new scalar fields / display options
//  and never touches vtk.js itself. Contours on the faults and on the planes
//  are computed here (marching triangles / squares), iso-surfaces of the
//  volumes with vtkImageMarchingCubes.
// =============================================================================
/* global vtk, SupCore */

const { vtkGenericRenderWindow } = vtk.Rendering.Misc;
const { vtkActor, vtkMapper, vtkColorTransferFunction, vtkVolume, vtkVolumeMapper, vtkCubeAxesActor, vtkAxesActor } = vtk.Rendering.Core;
const { vtkPolyData, vtkImageData, vtkPiecewiseFunction } = vtk.Common.DataModel;
const { vtkDataArray } = vtk.Common.Core;
const { vtkImageMarchingCubes } = vtk.Filters.General;
const { vtkOrientationMarkerWidget } = vtk.Interaction.Widgets;

export const BG = [0.137, 0.161, 0.196];
const LINES = [0.62, 0.66, 0.72];
export const FAULT_COLORS = [[0.85, 0.37, 0.01], [0.46, 0.44, 0.70], [0.11, 0.62, 0.47], [0.91, 0.16, 0.54],
                             [0.40, 0.65, 0.12], [0.90, 0.67, 0.01], [0.65, 0.46, 0.11], [0.40, 0.40, 0.40]];

// ----------------------------------------------------------------------------- colour maps
export const COLORMAPS = ["Cool to warm", "Rainbow", "Viridis", "Grey"];
const CMAP_NODES = {
    "Cool to warm": [[0.231, 0.299, 0.754], [0.552, 0.690, 0.996], [0.865, 0.865, 0.865], [0.958, 0.603, 0.482], [0.706, 0.016, 0.150]],
    Viridis: [[0.267, 0.005, 0.329], [0.283, 0.141, 0.458], [0.254, 0.265, 0.530], [0.207, 0.372, 0.553],
              [0.164, 0.471, 0.558], [0.128, 0.567, 0.551], [0.135, 0.659, 0.518], [0.267, 0.749, 0.441],
              [0.478, 0.821, 0.318], [0.741, 0.873, 0.150], [0.993, 0.906, 0.144]],
    Grey: [[0.05, 0.05, 0.05], [0.95, 0.95, 0.95]],
};

function hsv2rgb(h, s, v) {
    const i = Math.floor(h * 6), f = h * 6 - i, p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
    return [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][((i % 6) + 6) % 6];
}

/** Colour of t in [0, 1] for a named map. */
export function cmapColor(name, t) {
    t = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
    if (name === "Rainbow") return hsv2rgb(0.667 * (1 - t), 1, 1);
    const n = CMAP_NODES[name] || CMAP_NODES["Cool to warm"];
    const x = t * (n.length - 1), i = Math.min(n.length - 2, Math.floor(x)), f = x - i;
    return [0, 1, 2].map((k) => n[i][k] * (1 - f) + n[i + 1][k] * f);
}

/** {name, lo, hi, bands (0 = continuous)} -> colour of a value */
export function lutColor(lut, v) {
    const t = (v - lut.lo) / (lut.hi - lut.lo || 1);
    if (!lut.bands) return cmapColor(lut.name, t);
    const b = Math.min(lut.bands - 1, Math.max(0, Math.floor(t * lut.bands)));
    return cmapColor(lut.name, (b + 0.5) / lut.bands);
}

function makeCTF(lut) {
    const ctf = vtkColorTransferFunction.newInstance();
    const { lo, hi } = lut, span = hi - lo || 1;
    if (lut.bands) { // piecewise constant: two nodes per band
        const eps = span * 1e-6;
        for (let b = 0; b < lut.bands; ++b) {
            const c = cmapColor(lut.name, (b + 0.5) / lut.bands);
            ctf.addRGBPoint(lo + (span * b) / lut.bands + (b ? eps : 0), ...c);
            ctf.addRGBPoint(lo + (span * (b + 1)) / lut.bands - eps, ...c);
        }
    } else {
        for (let i = 0; i <= 64; ++i) ctf.addRGBPoint(lo + (span * i) / 64, ...cmapColor(lut.name, i / 64));
    }
    ctf.setNanColor(0.6, 0.6, 0.6, 1.0);
    return ctf;
}

// ----------------------------------------------------------------------------- data helpers
function polydata(points, { polys, lines } = {}) {
    const pd = vtkPolyData.newInstance();
    pd.getPoints().setData(points instanceof Float32Array ? points : Float32Array.from(points), 3);
    if (polys) pd.getPolys().setData(polys instanceof Uint32Array ? polys : Uint32Array.from(polys));
    if (lines) pd.getLines().setData(lines instanceof Uint32Array ? lines : Uint32Array.from(lines));
    return pd;
}

function scalars(values, name = "field") {
    return vtkDataArray.newInstance({ name, numberOfComponents: 1, values: Float32Array.from(values) });
}

function triCells(T) {
    const c = new Uint32Array((T.length / 3) * 4);
    for (let t = 0, o = 0; t < T.length; t += 3, o += 4) { c[o] = 3; c[o + 1] = T[t]; c[o + 2] = T[t + 1]; c[o + 3] = T[t + 2]; }
    return c;
}

function actorFor(pd, { color, opacity = 1, scalarsOn = false, offset = 0 } = {}) {
    const mapper = vtkMapper.newInstance({ scalarVisibility: scalarsOn });
    mapper.setInputData(pd);
    if (offset) { // push faces behind the contour lines drawn on them
        mapper.setResolveCoincidentTopologyToPolygonOffset();
        mapper.setRelativeCoincidentTopologyPolygonOffsetParameters(offset, offset);
    }
    const actor = vtkActor.newInstance();
    actor.setMapper(mapper);
    if (color) actor.getProperty().setColor(...color);
    actor.getProperty().setOpacity(opacity);
    return actor;
}

/** Iso-lines of point values on a triangle mesh (marching triangles). */
function triangleContours(P, T, values, levels) {
    const pts = [], cells = [];
    const cut = (a, b, lv) => {
        const t = (lv - values[a]) / (values[b] - values[a]);
        for (let k = 0; k < 3; ++k) pts.push(P[3 * a + k] + t * (P[3 * b + k] - P[3 * a + k]));
    };
    for (const lv of levels) {
        for (let t = 0; t < T.length; t += 3) {
            const v = [T[t], T[t + 1], T[t + 2]];
            const s = v.map((i) => values[i] >= lv);
            if ((s[0] === s[1] && s[1] === s[2]) || v.some((i) => !Number.isFinite(values[i]))) continue;
            const n0 = pts.length / 3;
            for (let e = 0; e < 3; ++e) if (s[e] !== s[(e + 1) % 3]) cut(v[e], v[(e + 1) % 3], lv);
            cells.push(2, n0, n0 + 1);
        }
    }
    return polydata(pts, { lines: cells });
}

/** Iso-lines on a structured (nu x nv) grid of 3D points (marching squares, saddles by the centre value). */
function gridContours(P, nu, nv, values, levels) {
    const pts = [], cells = [];
    const cut = (a, b, lv) => {
        const t = (lv - values[a]) / (values[b] - values[a]);
        for (let k = 0; k < 3; ++k) pts.push(P[3 * a + k] + t * (P[3 * b + k] - P[3 * a + k]));
        return pts.length / 3 - 1;
    };
    for (const lv of levels) {
        for (let j = 0; j + 1 < nv; ++j) {
            for (let i = 0; i + 1 < nu; ++i) {
                const c = [j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i]; // cyclic
                const val = c.map((q) => values[q]);
                if (!val.every(Number.isFinite)) continue;
                const s = val.map((x) => x >= lv);
                const x = [];
                for (let e = 0; e < 4; ++e) x.push(s[e] !== s[(e + 1) % 4] ? cut(c[e], c[(e + 1) % 4], lv) : -1);
                const hit = x.filter((q) => q >= 0);
                if (hit.length === 2) cells.push(2, hit[0], hit[1]);
                else if (hit.length === 4) {
                    const centre = (val[0] + val[1] + val[2] + val[3]) / 4 >= lv;
                    if (centre === s[0]) cells.push(2, x[0], x[1], 2, x[2], x[3]); // cut corners 1 and 3
                    else cells.push(2, x[3], x[0], 2, x[1], x[2]);                 // cut corners 0 and 2
                }
            }
        }
    }
    return polydata(pts, { lines: cells });
}

function boxOutline(b) {
    const P = [];
    for (let k = 0; k < 8; ++k) P.push(b[k & 1 ? 1 : 0], b[k & 2 ? 3 : 2], b[k & 4 ? 5 : 4]);
    const E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    return polydata(P, { lines: E.flatMap(([a, c]) => [2, a, c]) });
}

/** Quads of a structured grid whose 4 corners are finite (NaN points: no cell). */
function gridQuads(nu, nv, finite) {
    const cells = [];
    for (let j = 0; j + 1 < nv; ++j)
        for (let i = 0; i + 1 < nu; ++i) {
            const c = [j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i];
            if (!finite || c.every((q) => finite[q])) cells.push(4, ...c);
        }
    return cells;
}

function boundsOf(P, b = [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity]) {
    for (let i = 0; i < P.length; i += 3) {
        for (let k = 0; k < 3; ++k) {
            const v = P[i + k];
            if (v < b[2 * k]) b[2 * k] = v;
            if (v > b[2 * k + 1]) b[2 * k + 1] = v;
        }
    }
    return b;
}

/** Area-weighted cell -> vertex averaging on a triangle mesh. */
function makeAverager(P, T) {
    const nv = P.length / 3, nt = T.length / 3, A = new Float64Array(nt), W = new Float64Array(nv);
    for (let t = 0; t < nt; ++t) {
        const [a, b, c] = [T[3 * t], T[3 * t + 1], T[3 * t + 2]];
        const u = [0, 1, 2].map((k) => P[3 * b + k] - P[3 * a + k]), v = [0, 1, 2].map((k) => P[3 * c + k] - P[3 * a + k]);
        A[t] = 0.5 * Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]);
        W[a] += A[t]; W[b] += A[t]; W[c] += A[t];
    }
    return (cellValues) => {
        const out = new Float64Array(nv);
        for (let t = 0; t < nt; ++t) {
            const w = cellValues[t] * A[t];
            out[T[3 * t]] += w; out[T[3 * t + 1]] += w; out[T[3 * t + 2]] += w;
        }
        for (let i = 0; i < nv; ++i) out[i] = W[i] ? out[i] / W[i] : 0;
        return out;
    };
}

// ============================================================================= Scene
export class Scene {
    constructor(container) {
        this.grw = vtkGenericRenderWindow.newInstance({ background: BG, listenWindowResize: false });
        this.grw.setContainer(container);
        this.renderer = this.grw.getRenderer();
        this.rw = this.grw.getRenderWindow();
        this.resizeObserver = new ResizeObserver(() => { this.grw.resize(); this.render(); });
        this.resizeObserver.observe(container);

        this.axes = vtkCubeAxesActor.newInstance();
        this.axes.setCamera(this.renderer.getActiveCamera());
        this.axes.setAxisLabels(["x (E)", "y (N)", "z"]);
        this.axes.setGridLines(false);
        this.axes.getProperty().setColor(...LINES);
        const style = { fontColor: "#dfe3e8", fontFamily: "system-ui, sans-serif" };
        this.axes.setAxisTextStyle({ ...style, fontSize: 16 });
        this.axes.setTickTextStyle({ ...style, fontSize: 12 });

        this.marker = vtkOrientationMarkerWidget.newInstance({ actor: vtkAxesActor.newInstance(), interactor: this.grw.getInteractor() });
        this.marker.setEnabled(true);
        this.marker.setViewportCorner(vtkOrientationMarkerWidget.Corners.BOTTOM_LEFT);
        this.marker.setViewportSize(0.13);
        this.marker.setMinPixelSize(70);
        this.marker.setMaxPixelSize(140);

        this.props = [];
        this.pending = null;
        this.mode = null;
    }

    dispose() {
        this.resizeObserver.disconnect();
        this.marker.setEnabled(false);
        this.grw.delete();
    }

    render() { this.rw.render(); }

    clear() {
        for (const p of this.props) (p.isA("vtkVolume") ? this.renderer.removeVolume(p) : this.renderer.removeActor(p));
        this.renderer.removeActor(this.axes);
        this.props = [];
    }

    add(p) {
        if (p.isA("vtkVolume")) this.renderer.addVolume(p);
        else this.renderer.addActor(p);
        this.props.push(p);
        return p;
    }

    setBounds(b, resetCamera) {
        this.bounds = b;
        this.axes.setDataBounds(b);
        this.renderer.addActor(this.axes);
        if (resetCamera) this.resetCamera();
    }

    // ------------------------------------------------------------------ builder
    /** Faults of a spec in their own colours, grids as translucent planes / outlines. */
    showPreview(spec, geoms) {
        const first = this.mode !== "preview";
        this.clear();
        this.mode = "preview";
        let b;
        geoms.forEach(({ V, T }, i) => {
            if (!T.length) return;
            const a = this.add(actorFor(polydata(V, { polys: triCells(T) }), { color: FAULT_COLORS[i % FAULT_COLORS.length] }));
            a.getProperty().setEdgeVisibility(true);
            a.getProperty().setEdgeColor(0.15, 0.15, 0.15);
            b = boundsOf(V, b);
        });
        for (const g of spec.grids || []) {
            const { points, dims } = SupCore.gridPoints(g);
            b = boundsOf(points, b);
            if (g.type === "volume") this.add(actorFor(boxOutline(g.bounds), { color: LINES }));
            else {
                const [nu, nv] = dims, P = points, corner = [0, nu - 1, nu * nv - 1, nu * (nv - 1)];
                const quad = Float32Array.from(corner.flatMap((q) => [P[3 * q], P[3 * q + 1], P[3 * q + 2]]));
                this.add(actorFor(polydata(quad, { polys: [4, 0, 1, 2, 3] }), { color: [0.55, 0.62, 0.72], opacity: 0.25 }));
                this.add(actorFor(polydata(quad, { lines: [5, 0, 1, 2, 3, 0] }), { color: LINES }));
            }
        }
        if (b) this.setBounds(b, first);
        this.render();
    }

    // ------------------------------------------------------------------ viewer
    showProject(prj) {
        this.clear();
        this.mode = "project";
        // all the faults in one mesh
        const nv = prj.faults.reduce((s, f) => s + f.V.length / 3, 0), nt = prj.ntot;
        const V = new Float64Array(nv * 3), T = new Int32Array(nt * 3);
        let ov = 0, ot = 0;
        for (const f of prj.faults) {
            V.set(f.V, ov * 3);
            for (let i = 0; i < f.T.length; ++i) T[ot * 3 + i] = f.T[i] + ov;
            ov += f.V.length / 3;
            ot += f.T.length / 3;
        }
        this.fault = { V, T, average: makeAverager(V, T), pd: polydata(V, { polys: triCells(T) }) };
        this.fault.actor = this.add(actorFor(this.fault.pd, { scalarsOn: true, offset: 2 }));
        this.fault.lines = this.add(actorFor(polydata([]), { color: [0.05, 0.05, 0.05] }));
        this.fault.lines.getProperty().setLineWidth(1.6);

        let b = boundsOf(V);
        this.grids = prj.grids.map((g) => {
            b = boundsOf(g.points, b);
            const [nu, nv2, nz] = g.dims;
            if (g.type === "volume") {
                const P = g.points, img = vtkImageData.newInstance();
                img.setDimensions(nu, nv2, nz);
                img.setOrigin(P[0], P[1], P[2]);
                const sp = (a, i, n) => (n > 1 ? (P[3 * a + i] - P[i]) / (n - 1) : 1) || 1;
                img.setSpacing(sp(nu - 1, 0, nu), sp(nu * (nv2 - 1), 1, nv2), sp(nu * nv2 * (nz - 1), 2, nz));
                img.getPointData().setScalars(scalars(new Float32Array(g.n)));
                const mapper = vtkVolumeMapper.newInstance();
                mapper.setInputData(img);
                const gb = img.getBounds(), diag = Math.hypot(gb[1] - gb[0], gb[3] - gb[2], gb[5] - gb[4]);
                mapper.setSampleDistance(diag / 400);
                mapper.setMaximumSamplesPerRay(2000);
                const volume = vtkVolume.newInstance();
                volume.setMapper(mapper);
                const prop = volume.getProperty();
                prop.setInterpolationTypeToLinear();
                prop.setShade(false);
                prop.setScalarOpacityUnitDistance(0, Math.max(diag / 60, 1e-6));
                return { g, img, volume: this.add(volume), outline: this.add(actorFor(boxOutline(gb), { color: LINES })), isos: [] };
            }
            const pd = polydata(g.points, { polys: gridQuads(nu, nv2) });
            const surf = this.add(actorFor(pd, { scalarsOn: true, offset: 2 }));
            surf.getMapper().setInterpolateScalarsBeforeMapping(true);
            const lines = this.add(actorFor(polydata([]), { color: [0.08, 0.08, 0.08] }));
            lines.getProperty().setLineWidth(1.2);
            return { g, pd, surf, lines, nu, nv: nv2 };
        });
        this.setBounds(b, true);
    }

    /** Coalesce the updates of a burst of slider events into one per frame. */
    update(state) {
        if (this.mode !== "project") return;
        const first = !this.pending;
        this.pending = state;
        if (first) requestAnimationFrame(() => { const s = this.pending; this.pending = null; this._update(s); });
    }

    _update({ fault, planes, volumes }) {
        // faults: cell values, or area-weighted vertex values for smooth colours and contours
        const F = this.fault, fm = F.actor.getMapper();
        F.pd.getCellData().setScalars(scalars(fault.values));
        const pv = F.average(fault.values);
        F.pd.getPointData().setScalars(scalars(pv));
        if (fault.smooth) { fm.setScalarModeToUsePointData(); fm.setInterpolateScalarsBeforeMapping(true); }
        else fm.setScalarModeToUseCellData();
        fm.setLookupTable(makeCTF(fault.lut));
        fm.setScalarRange(fault.lut.lo, fault.lut.hi);
        F.pd.modified();
        F.actor.setVisibility(fault.show);
        F.actor.getProperty().setEdgeVisibility(fault.edges);
        F.actor.getProperty().setEdgeColor(0.2, 0.2, 0.2);
        F.lines.getMapper().setInputData(triangleContours(F.V, F.T, pv, fault.lines ? fault.levels : []));
        F.lines.setVisibility(fault.show && fault.lines);

        for (const view of this.grids) {
            const d = view.g.type === "volume" ? volumes : planes;
            if (!d) continue;
            const values = d.values[view.g.name], visible = d.visible[view.g.name];
            if (view.g.type === "volume") this._updateVolume(view, values, visible, d);
            else {
                const m = view.surf.getMapper();
                const finite = values.map(Number.isFinite);
                view.pd.getPolys().setData(Uint32Array.from(gridQuads(view.nu, view.nv, finite)));
                view.pd.getPointData().setScalars(scalars(values.map((v) => (Number.isFinite(v) ? v : d.lut.lo))));
                view.pd.modified();
                m.setLookupTable(makeCTF(d.lut));
                m.setScalarRange(d.lut.lo, d.lut.hi);
                view.surf.setVisibility(visible && d.showSurface);
                view.lines.getMapper().setInputData(gridContours(view.g.points, view.nu, view.nv, values, d.lines ? d.levels : []));
                view.lines.setVisibility(visible && d.lines);
            }
        }
        this.render();
    }

    _updateVolume(view, values, visible, d) {
        const { lo, hi } = d.lut;
        view.img.getPointData().setScalars(scalars(values.map((v) => (Number.isFinite(v) ? v : lo))));
        view.img.modified();
        const prop = view.volume.getProperty();
        prop.setRGBTransferFunction(0, makeCTF(d.lut));
        const otf = vtkPiecewiseFunction.newInstance(), mx = d.opacity, mid = 0.5 * (lo + hi);
        const nodes = { "Ramp up": [[lo, 0], [hi, mx]], "Ramp down": [[lo, mx], [hi, 0]], Uniform: [[lo, mx], [hi, mx]] }[d.opacityMode]
            || [[lo, mx], [mid, 0], [hi, mx]]; // V-shape: highlight both extremes
        for (const [x, y] of nodes) otf.addPoint(x, y);
        prop.setScalarOpacity(0, otf);
        view.volume.getMapper().modified();
        view.outline.setVisibility(visible);
        view.volume.setVisibility(visible && d.mode.includes("Volume"));

        for (const a of view.isos) { this.renderer.removeActor(a); this.props.splice(this.props.indexOf(a), 1); }
        view.isos = [];
        if (visible && d.mode.includes("Iso")) {
            for (const lv of d.levels) {
                const mc = vtkImageMarchingCubes.newInstance({ contourValue: lv, computeNormals: true, mergePoints: true });
                mc.setInputData(view.img);
                const out = mc.getOutputData();
                if (!out.getNumberOfPoints()) continue;
                const a = this.add(actorFor(out, { color: lutColor({ ...d.lut, bands: 0 }, lv), opacity: d.isoOpacity }));
                view.isos.push(a);
            }
        }
    }

    // ------------------------------------------------------------------ camera
    /** South-East, from above: the usual geological 3D view (z up). */
    resetCamera() {
        const cam = this.renderer.getActiveCamera();
        this.renderer.resetCamera(this.bounds);
        const fp = cam.getFocalPoint(), d = cam.getDistance();
        cam.setViewUp(0, 0, 1);
        cam.setPosition(fp[0] + 0.55 * d, fp[1] - 0.65 * d, fp[2] + 0.52 * d);
        this.renderer.resetCamera(this.bounds);
        this.render();
    }

    view(which) {
        const cam = this.renderer.getActiveCamera(), fp = cam.getFocalPoint(), d = cam.getDistance();
        if (which === "top") { cam.setPosition(fp[0], fp[1], fp[2] + d); cam.setViewUp(0, 1, 0); }
        else if (which === "south") { cam.setPosition(fp[0], fp[1] - d, fp[2]); cam.setViewUp(0, 0, 1); }
        else { cam.setPosition(fp[0] + d, fp[1], fp[2]); cam.setViewUp(0, 0, 1); }
        this.renderer.resetCamera(this.bounds);
        this.render();
    }

    async screenshot() {
        const [url] = await this.rw.captureImages();
        return url;
    }
}
