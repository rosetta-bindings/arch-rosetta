#!/usr/bin/env python3
# =============================================================================
#  Superposition — PHASE 1: model builder
#
#  Build the model (faults, boundary conditions, material, half-space), choose
#  the loadings to superpose (Andersonian gradient remote, uniform remote,
#  fault pressures, thermal field) and the observation grids (horizontal
#  planes, vertical sections, 3D volumes), then run the n basis simulations
#  and save everything to a project file (.npz) that viewer.py explores in
#  real time.
#
#  The simulations run in a separate process (core.py compute ...) so the GUI
#  stays responsive; the model definition is saved next to the project as
#  <project>.spec.json and can be reopened here.
#
#  Run:  python3 builder.py [definition.json]
# =============================================================================

import copy
import json
import os
import sys

import numpy as np
from PySide6.QtCore import QProcess, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

import core
import scene
import theme
import ui

HERE = os.path.dirname(os.path.abspath(__file__))
BC_TYPES = ("free", "fixed")
SOLVERS = ("seidel", "jacobi", "gmres", "hmatrix-gmres")


def dspin(value, lo=-1e8, hi=1e8, decimals=1, step=100.0, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(" " + suffix)
    w.setKeyboardTracking(False)
    return w


def ispin(value, lo=2, hi=1000):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setValue(value)
    w.setKeyboardTracking(False)
    return w


# =============================================================================
# Dialogs
# =============================================================================
class FaultDialog(QDialog):
    """Generated fault: elliptical or rectangular tipline, optional curvature."""

    def __init__(self, parent, name):
        super().__init__(parent)
        self.setWindowTitle("Add a fault")
        f = QFormLayout(self)
        self.name = QLineEdit(name)
        self.tipline = QComboBox()
        self.tipline.addItems(["ellipse", "rectangle"])
        self.cx, self.cy = dspin(0.0, suffix="m"), dspin(0.0, suffix="m")
        self.strike = dspin(0.0, 0, 360, 1, 5, "deg")
        self.dip = dspin(60.0, 1, 90, 1, 5, "deg")
        self.length = dspin(6000.0, 1, 1e7, 0, 500, "m")
        self.top = dspin(-500.0, -1e6, 0, 0, 100, "m")
        self.bottom = dspin(-5000.0, -1e6, 0, 0, 100, "m")
        self.bend_strike = dspin(0.0, -1e6, 1e6, 0, 100, "m")
        self.bend_strike.setToolTip("Sagitta of the curvature along strike (fault curved in map view)")
        self.bend_dip = dspin(0.0, -1e6, 1e6, 0, 100, "m")
        self.bend_dip.setToolTip("Sagitta of the curvature down dip (> 0: listric)")
        self.h = dspin(400.0, 1, 1e5, 0, 50, "m")
        for lbl, w in (("Name", self.name), ("Tipline", self.tipline), ("Center x (E)", self.cx),
                       ("Center y (N)", self.cy), ("Strike (from N, cw)", self.strike),
                       ("Dip (to the right)", self.dip), ("Length along strike", self.length),
                       ("Top z", self.top), ("Bottom z", self.bottom),
                       ("Curvature along strike", self.bend_strike), ("Curvature down dip", self.bend_dip),
                       ("Element size", self.h)):
            f.addRow(lbl, w)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def entry(self):
        return dict(name=self.name.text().strip() or "fault",
                    surface=dict(center=[self.cx.value(), self.cy.value()], strike=self.strike.value(),
                                 dip=self.dip.value(), length=self.length.value(),
                                 top=max(self.top.value(), self.bottom.value()),
                                 bottom=min(self.top.value(), self.bottom.value()), h=self.h.value(),
                                 tipline=self.tipline.currentText(),
                                 bend_strike=self.bend_strike.value(), bend_dip=self.bend_dip.value()))


class GridDialog(QDialog):
    """Edit one observation grid (hplane | vplane | volume)."""

    def __init__(self, parent, g):
        super().__init__(parent)
        self.g = copy.deepcopy(g)
        t = g["type"]
        self.setWindowTitle({"hplane": "Horizontal plane", "vplane": "Vertical section",
                             "volume": "3D volume"}[t])
        f = QFormLayout(self)
        self.w = {}
        self.name = QLineEdit(g["name"])
        f.addRow("Name", self.name)
        if t == "hplane":
            fields = [("z", "z", "f"), ("xmin", "x min", "f"), ("xmax", "x max", "f"),
                      ("ymin", "y min", "f"), ("ymax", "y max", "f"), ("nx", "nx", "i"), ("ny", "ny", "i")]
        elif t == "vplane":
            fields = [("x1", "x start", "f"), ("y1", "y start", "f"), ("x2", "x end", "f"),
                      ("y2", "y end", "f"), ("zmin", "z min", "f"), ("zmax", "z max", "f"),
                      ("nu", "n along", "i"), ("nz", "n vertical", "i")]
        else:
            fields = [(("bounds", i), lbl, "f") for i, lbl in
                      enumerate(("x min", "x max", "y min", "y max", "z min", "z max"))]
            fields += [(("dims", i), lbl, "i") for i, lbl in enumerate(("nx", "ny", "nz"))]
        for key, lbl, typ in fields:
            v = g[key[0]][key[1]] if isinstance(key, tuple) else g[key]
            w = dspin(v, suffix="m") if typ == "f" else ispin(v)
            w.valueChanged.connect(self._update_count)
            self.w[key] = w
            f.addRow(lbl, w)
        self.count = QLabel()
        f.addRow("Points", self.count)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self._update_count()

    def grid(self):
        g = self.g
        g["name"] = self.name.text().strip() or g["name"]
        for key, w in self.w.items():
            v = w.value()
            if isinstance(key, tuple):
                g[key[0]][key[1]] = v
            else:
                g[key] = v
        return g

    def _update_count(self):
        self.count.setText(f"{core.grid_npoints(self.grid()):,}")


# =============================================================================
# Main window
# =============================================================================
class Builder(QMainWindow):
    def __init__(self, path=None):
        super().__init__()
        self.setWindowTitle("Arch superposition — model builder")
        self.resize(1500, 950)
        self.faults = []   # spec entries (geometry included)
        self.geom = []     # (V, T) per fault
        self.grids = []
        self.proc = None
        self.last_project = None
        self._build_ui()
        self._build_menu()
        self.set_spec(core.demo_spec() if path is None else self._read_json(path), path or "demo")

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        tabs = QTabWidget()
        tabs.addTab(self._faults_tab(), "Faults")
        tabs.addTab(self._material_tab(), "Material")
        tabs.addTab(self._loading_tab(), "Loading")
        tabs.addTab(self._grids_tab(), "Grids")
        tabs.addTab(self._solver_tab(), "Solver")
        tabs.setMinimumWidth(520)

        self.vtk = scene.QVTKRenderWindowInteractor()
        self.ren = scene.new_renderer()
        self.vtk.GetRenderWindow().AddRenderer(self.ren)
        self.style = scene.trackball_interaction(self.vtk)
        self.marker = scene.orientation_widget(self.vtk)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.progress = QProgressBar()
        self.btn_compute = QPushButton("Compute && save project…")
        self.btn_compute.setObjectName("primary")
        self.btn_compute.clicked.connect(self.compute)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_view = QPushButton("Open in viewer")
        self.btn_view.setEnabled(False)
        self.btn_view.clicked.connect(self.open_viewer)
        self.summary = QLabel()

        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        row = QHBoxLayout()
        row.addWidget(self.summary, 1)
        row.addWidget(self.progress, 1)
        row.addWidget(self.btn_compute)
        row.addWidget(self.btn_stop)
        row.addWidget(self.btn_view)
        bl.addLayout(row)
        bl.addWidget(self.log)

        right = QSplitter(Qt.Vertical)
        right.addWidget(self.vtk)
        right.addWidget(bottom)
        right.setSizes([700, 220])
        split = QSplitter(Qt.Horizontal)
        split.addWidget(tabs)
        split.addWidget(right)
        split.setSizes([540, 960])
        self.setCentralWidget(split)

    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        for text, slot, key in (("New (empty)", self.new_empty, QKeySequence.New),
                                ("Demo model", lambda: self.set_spec(core.demo_spec(), "demo"), None),
                                ("Open definition…", self.open_spec, QKeySequence.Open),
                                ("Save definition…", self.save_spec, QKeySequence.Save),
                                (None, None, None),
                                ("Compute && save project…", self.compute, None),
                                ("Open a project in the viewer…", self.open_viewer_file, None),
                                (None, None, None),
                                ("Quit", self.close, QKeySequence.Quit)):
            if text is None:
                m.addSeparator()
                continue
            a = QAction(text, self)
            a.triggered.connect(ui.deferred(slot))  # let the menu close before any dialog opens
            if key is not None:
                a.setShortcut(key)
            m.addAction(a)

    def _faults_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.ftable = QTableWidget(0, 6)
        self.ftable.setHorizontalHeaderLabels(["Name", "Triangles", "Normal", "Strike", "Dip", "Pressure"])
        hh = self.ftable.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, 6):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hh.setMinimumSectionSize(40)
        self.ftable.itemChanged.connect(self._fault_renamed)
        v.addWidget(self.ftable)
        row = QHBoxLayout()
        for text, slot in (("Load TSurf…", self.load_tsurf), ("Load mesh…", self.load_mesh),
                           ("Add fault…", self.add_fault), ("Remove", self.remove_fault)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Set all:"))
        for ax in core.AXES:
            c = QComboBox()
            c.addItems(["—", *BC_TYPES])
            c.setToolTip(f"Set the {ax} BC of every fault")
            c.activated.connect(lambda i, ax=ax, c=c: self._set_all_bc(ax, c))
            row.addWidget(QLabel(ax))
            row.addWidget(c)
        v.addLayout(row)
        note = QLabel(
            "<small>BCs must stay <b>linear</b> for superposition to be exact: each axis is either "
            "traction-free (<i>free</i>) or displacement-fixed (<i>fixed</i>), no friction. "
            "A fluid pressure is a normal traction: it requires <i>Normal = free</i>. "
            "Beware that a free normal axis lets compressive loads interpenetrate the fault walls.</small>")
        note.setWordWrap(True)
        v.addWidget(note)
        return w

    def _material_tab(self):
        w = QWidget()
        f = QFormLayout(w)
        self.young = dspin(30.0, 0.001, 1e4, 2, 1, "GPa")
        self.poisson = dspin(0.25, 0.0, 0.499, 3, 0.01)
        self.density = dspin(2700.0, 1, 2e4, 0, 50, "kg/m³")
        self.hs = QCheckBox("Half-space (free surface at z = 0)")
        for wid in (self.young, self.poisson, self.density):
            wid.valueChanged.connect(self._changed)
        self.hs.toggled.connect(self._changed)
        f.addRow("Young modulus", self.young)
        f.addRow("Poisson ratio", self.poisson)
        f.addRow("Density", self.density)
        f.addRow(self.hs)
        note = QLabel("<small>E and ν are frozen in the project (the BEM response depends on them). "
                      "The density is only the default of the lithostatic gradient: it can be changed "
                      "in the viewer, as can the thermal expansion coefficient.</small>")
        note.setWordWrap(True)
        f.addRow(note)
        return w

    def _loading_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.ld = {}
        for key, text, tip in (
                ("remote_gradient", "Andersonian remote, gradient with depth (4 simulations)",
                 "σij = z·Sij for xx, xy, yy, zz. Gives θ, R̄, ρ and the differential gradient in the viewer."),
                ("remote_uniform", "Andersonian remote, uniform (4 simulations)",
                 "σij = constant for xx, xy, yy, zz. Same θ and R̄, its own magnitudes."),
                ("pressure_uniform", "Fault pressure, uniform (1 simulation per pressurized fault)",
                 "Unit normal traction (opening) on one fault at a time."),
                ("pressure_gradient", "Fault pressure, gradient with depth (1 simulation per pressurized fault)",
                 "Normal traction = depth (1 Pa/m), e.g. hydrostatic pressure."),
                ("thermal", "Thermal field T(z) = T0 + G·depth (2 simulations)",
                 "Uses arch.TemperatureField: a uniform and a gradient part, α and the reference "
                 "temperature are set in the viewer.")):
            c = QCheckBox(text)
            c.setToolTip(tip)
            c.toggled.connect(self._changed)
            self.ld[key] = c
            v.addWidget(c)
        self.nsim = QLabel()
        v.addWidget(self.nsim)
        self.bases_list = QListWidget()
        v.addWidget(self.bases_list)
        return w

    def _grids_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.glist = QListWidget()
        self.glist.itemDoubleClicked.connect(lambda *_: self.edit_grid())
        v.addWidget(self.glist)
        row = QHBoxLayout()
        for text, slot in (("+ Horizontal", lambda: self.add_grid("hplane")),
                           ("+ Vertical", lambda: self.add_grid("vplane")),
                           ("+ Volume", lambda: self.add_grid("volume")),
                           ("Edit…", self.edit_grid), ("Remove", self.remove_grid)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        v.addLayout(row)
        note = QLabel("<small>Every grid point is computed for every simulation (stress + displacement). "
                      "Points too close to a fault are singular: the viewer clips the colour range "
                      "by percentiles. In a half-space, points above z = 0 are left empty.</small>")
        note.setWordWrap(True)
        v.addWidget(note)
        return w

    def _solver_tab(self):
        w = QWidget()
        f = QFormLayout(w)
        self.solver = QComboBox()
        self.solver.addItems(SOLVERS)
        self.eps = QLineEdit("1e-9")
        self.maxiter = ispin(1000, 1, 1000000)
        self.ncores = ispin(os.cpu_count() or 1, 1, 256)
        f.addRow("Solver", self.solver)
        f.addRow("Tolerance (eps)", self.eps)
        f.addRow("Max iterations", self.maxiter)
        f.addRow("Cores (post-process)", self.ncores)
        note = QLabel("<small>The remote is a Python callback (arch.UserRemote): keep to the "
                      "single-threaded solvers listed here.</small>")
        note.setWordWrap(True)
        f.addRow(note)
        return w

    # ------------------------------------------------------------------ spec <-> UI
    def set_spec(self, spec, origin=""):
        self._loading = True
        self.faults, self.geom = [], []
        for f in spec["faults"]:
            self._append_fault(dict(f))
        m = spec["material"]
        self.young.setValue(m["young"] / 1e9)
        self.poisson.setValue(m["poisson"])
        self.density.setValue(m["density"])
        self.hs.setChecked(spec.get("half_space", True))
        for k, c in self.ld.items():
            c.setChecked(bool(spec["loads"].get(k, False)))
        self.grids = [copy.deepcopy(g) for g in spec.get("grids", [])]
        s = spec.get("solver", {})
        self.solver.setCurrentText(s.get("name", "seidel"))
        self.eps.setText(str(s.get("eps", 1e-9)))
        self.maxiter.setValue(int(s.get("maxIter", 1000)))
        self.ncores.setValue(int(s.get("nbCores", os.cpu_count() or 1)))
        self.spec_name = spec.get("name", "model")
        self._loading = False
        self._refresh_fault_table()
        self._refresh_grid_list()
        self._changed()
        scene.oblique_camera(self.ren)
        self.vtk.GetRenderWindow().Render()
        self.msg(f"model definition loaded ({origin})")

    def spec(self):
        faults = []
        for f, (V, T) in zip(self.faults, self.geom):
            e = {k: v for k, v in f.items() if k not in ("vertices", "triangles")}
            if "rect" not in e and "surface" not in e:
                e["vertices"] = V.ravel().tolist()
                e["triangles"] = T.ravel().tolist()
            faults.append(e)
        try:
            eps = float(self.eps.text())
        except ValueError:
            eps = 1e-9
        return dict(
            name=self.spec_name,
            material=dict(young=self.young.value() * 1e9, poisson=self.poisson.value(),
                          density=self.density.value()),
            half_space=self.hs.isChecked(),
            faults=faults,
            loads={k: c.isChecked() for k, c in self.ld.items()},
            grids=copy.deepcopy(self.grids),
            solver=dict(name=self.solver.currentText(), eps=eps, maxIter=self.maxiter.value(),
                        nbCores=self.ncores.value()),
        )

    def _changed(self, *_):
        if getattr(self, "_loading", False):
            return
        spec = self.spec()
        bases = core.basis_list(spec)
        self.bases_list.clear()
        self.bases_list.addItems([f"{b['name']:14s}  ({b['kind']})" for b in bases])
        npts = sum(core.grid_npoints(g) for g in self.grids)
        ntri = sum(len(T) for _, T in self.geom)
        self.nsim.setText(f"<b>{len(bases)} simulations</b> × ({ntri:,} triangles, {npts:,} grid points)")
        self.summary.setText(f"{len(self.faults)} faults · {ntri:,} triangles · {len(bases)} simulations · "
                             f"{len(self.grids)} grids · {npts:,} points")
        self._refresh_scene()

    # ------------------------------------------------------------------ faults
    def _unique(self, name):
        names = {f["name"] for f in self.faults}
        if name not in names:
            return name
        i = 2
        while f"{name}_{i}" in names:
            i += 1
        return f"{name}_{i}"

    def _append_fault(self, f):
        V, T = core.fault_geometry(f)
        f["name"] = self._unique(f.get("name", "fault"))
        f.setdefault("bc", dict(normal="free", strike="free", dip="free"))
        f.setdefault("pressure", f["bc"]["normal"] == "free")
        self.faults.append(f)
        self.geom.append((V, T))

    def _refresh_fault_table(self):
        t = self.ftable
        t.blockSignals(True)
        t.setRowCount(len(self.faults))
        for i, (f, (V, T)) in enumerate(zip(self.faults, self.geom)):
            t.setItem(i, 0, QTableWidgetItem(f["name"]))
            it = QTableWidgetItem(str(len(T)))
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            t.setItem(i, 1, it)
            for j, ax in enumerate(core.AXES):
                c = QComboBox()
                c.addItems(BC_TYPES)
                c.setCurrentText(f["bc"][ax])
                c.currentTextChanged.connect(lambda v, i=i, ax=ax: self._set_bc(i, ax, v))
                t.setCellWidget(i, 2 + j, c)
            p = QCheckBox()
            p.setChecked(bool(f.get("pressure")))
            p.setEnabled(f["bc"]["normal"] == "free")
            p.toggled.connect(lambda v, i=i: self._set_pressure(i, v))
            t.setCellWidget(i, 5, p)
        t.blockSignals(False)

    def _fault_renamed(self, item):
        if item.column() != 0:
            return
        i = item.row()
        old = self.faults[i]["name"]
        self.faults[i]["name"] = "__tmp__"
        self.faults[i]["name"] = self._unique(item.text().strip() or old)
        if self.faults[i]["name"] != item.text():
            self.ftable.blockSignals(True)
            item.setText(self.faults[i]["name"])
            self.ftable.blockSignals(False)
        self._changed()

    def _set_bc(self, i, ax, v):
        self.faults[i]["bc"][ax] = v
        if ax == "normal":
            w = self.ftable.cellWidget(i, 5)
            w.setEnabled(v == "free")
            if v != "free":
                w.setChecked(False)
        self._changed()

    def _set_all_bc(self, ax, combo):
        if combo.currentIndex() == 0:
            return
        for i in range(len(self.faults)):
            self.ftable.cellWidget(i, 2 + core.AXES.index(ax)).setCurrentText(combo.currentText())
        combo.setCurrentIndex(0)

    def _set_pressure(self, i, v):
        self.faults[i]["pressure"] = v
        self._changed()

    def load_tsurf(self):
        path = ui.open_file(self, "Load Gocad TSurf faults", "TSurf (*.ts);;All files (*)", "faults")
        if not path:
            return
        try:
            surfs = core.read_tsurf(path)
        except Exception as e:
            return self.error(f"cannot read {path}: {e}")
        for name, V, T in surfs:
            self._append_fault(dict(name=name, vertices=V.ravel().tolist(), triangles=T.ravel().tolist()))
            self.msg(f"loaded '{self.faults[-1]['name']}': {len(T)} triangles from {os.path.basename(path)}")
        self._after_geometry_change()

    def load_mesh(self):
        path = ui.open_file(self, "Load a triangulated surface",
                            "Meshes (*.obj *.stl *.ply *.vtp *.vtk);;All files (*)", "faults")
        if not path:
            return
        try:
            V, T = scene.read_mesh_file(path)
        except Exception as e:
            return self.error(f"cannot read {path}: {e}")
        name = os.path.splitext(os.path.basename(path))[0]
        self._append_fault(dict(name=name, vertices=V.ravel().tolist(), triangles=T.ravel().tolist()))
        self.msg(f"loaded '{self.faults[-1]['name']}': {len(T)} triangles")
        self._after_geometry_change()

    def add_fault(self):
        d = FaultDialog(self, self._unique(f"F{len(self.faults) + 1}"))
        if d.exec():
            self._append_fault(d.entry())
            self._after_geometry_change()

    def remove_fault(self):
        rows = sorted({i.row() for i in self.ftable.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.faults[r]
            del self.geom[r]
        self._after_geometry_change()

    def _after_geometry_change(self):
        self._refresh_fault_table()
        self._changed()
        scene.oblique_camera(self.ren)
        self.vtk.GetRenderWindow().Render()

    # ------------------------------------------------------------------ grids
    def _fault_bounds(self):
        if not self.geom:
            return np.array([-5000, 5000, -5000, 5000, -5000, 0.0])
        P = np.concatenate([V for V, _ in self.geom])
        lo, hi = P.min(axis=0), P.max(axis=0)
        return np.array([lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]])

    def _default_grid(self, t):
        b = self._fault_bounds()
        m = 0.5 * max(b[1] - b[0], b[3] - b[2], 1.0)
        top = min(0.0, b[5] + m) if self.hs.isChecked() else b[5] + m
        bot = b[4] - 0.5 * m
        n = sum(1 for g in self.grids if g["type"] == t) + 1
        if t == "hplane":
            z = round(0.5 * (b[4] + b[5]))
            return dict(name=f"z={z / 1000:g}km", type=t, z=z, xmin=b[0] - m, xmax=b[1] + m,
                        ymin=b[2] - m, ymax=b[3] + m, nx=61, ny=61)
        if t == "vplane":
            yc = 0.5 * (b[2] + b[3])
            return dict(name=f"section{n}", type=t, x1=b[0] - m, y1=yc, x2=b[1] + m, y2=yc,
                        zmin=bot, zmax=top, nu=61, nz=31)
        return dict(name=f"volume{n}", type=t,
                    bounds=[b[0] - m, b[1] + m, b[2] - m, b[3] + m, bot, top - (100.0 if top == 0 else 0.0)],
                    dims=[31, 31, 16])

    def add_grid(self, t):
        d = GridDialog(self, self._default_grid(t))
        if d.exec():
            self.grids.append(d.grid())
            self._refresh_grid_list()
            self._changed()

    def edit_grid(self):
        i = self.glist.currentRow()
        if i < 0:
            return
        d = GridDialog(self, self.grids[i])
        if d.exec():
            self.grids[i] = d.grid()
            self._refresh_grid_list()
            self._changed()

    def remove_grid(self):
        i = self.glist.currentRow()
        if i >= 0:
            del self.grids[i]
            self._refresh_grid_list()
            self._changed()

    def _refresh_grid_list(self):
        self.glist.clear()
        for g in self.grids:
            self.glist.addItem(f"{g['name']}   [{g['type']}]   {core.grid_npoints(g):,} points")

    # ------------------------------------------------------------------ scene
    def _refresh_scene(self):
        ren = self.ren
        ren.RemoveAllViewProps()
        for i, (V, T) in enumerate(self.geom):
            pd = scene.triangles_polydata(V, T)
            ren.AddActor(scene.actor_for(pd, scene.FAULT_COLORS[i % len(scene.FAULT_COLORS)], edges=True))
        bounds = list(self._fault_bounds())
        for g in self.grids:
            P, dims = core.grid_points(g)
            ds = scene.grid_dataset(P, dims, g["type"])
            if g["type"] == "volume":
                ren.AddActor(scene.actor_for(scene.outline(ds), theme.VTK_LINES))
            else:
                a = scene.actor_for(scene.surface_filter(ds), (0.16, 0.71, 0.85), opacity=0.22)
                ren.AddActor(a)
                ren.AddActor(scene.actor_for(scene.outline(ds), theme.VTK_LINES))
            lo, hi = P.min(axis=0), P.max(axis=0)
            bounds = [min(bounds[0], lo[0]), max(bounds[1], hi[0]), min(bounds[2], lo[1]),
                      max(bounds[3], hi[1]), min(bounds[4], lo[2]), max(bounds[5], hi[2])]
        ren.AddActor(scene.cube_axes(ren, bounds))
        self.vtk.GetRenderWindow().Render()

    # ------------------------------------------------------------------ files
    def _read_json(self, path):
        with open(path) as fh:
            return json.load(fh)

    def new_empty(self):
        s = core.demo_spec()
        s.update(name="model", faults=[], grids=[])
        self.set_spec(s, "empty")

    def open_spec(self):
        path = ui.open_file(self, "Open a model definition", "Definition (*.json);;All files (*)", "spec")
        if path:
            try:
                self.set_spec(self._read_json(path), path)
            except Exception as e:
                self.error(f"cannot read {path}: {e}")

    def save_spec(self, path=None):
        if not path:
            path = ui.save_file(self, "Save model definition", f"{self.spec_name}.json",
                                "Definition (*.json)", "spec", ".json")
        if not path:
            return None
        with open(path, "w") as fh:
            json.dump(self.spec(), fh)
        self.msg(f"definition saved to {path}")
        return path

    # ------------------------------------------------------------------ compute
    def compute(self):
        if self.proc is not None:
            return
        spec = self.spec()
        errs = core.validate_spec(spec)
        fatal = [e for e in errs if "will be NaN" not in e]
        if fatal:
            return self.error("cannot compute: " + "; ".join(fatal))
        for e in errs:
            self.msg(f"warning: {e}")
        out = ui.save_file(self, "Save project", f"{self.spec_name}.npz", "Project (*.npz)", "project", ".npz")
        if not out:
            return
        spec_path = out[:-4] + ".spec.json"
        self.spec_name = os.path.splitext(os.path.basename(out))[0]
        spec["name"] = self.spec_name
        with open(spec_path, "w") as fh:
            json.dump(spec, fh)
        self.msg(f"definition saved to {spec_path}")
        self.last_project = out
        self.btn_view.setEnabled(False)
        self.progress.setValue(0)
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._on_output)
        self.proc.finished.connect(self._on_finished)
        self.proc.start(sys.executable, ["-u", os.path.join(HERE, "core.py"), "compute", spec_path, out])
        self.btn_compute.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.msg(f"computing {len(core.basis_list(spec))} simulations…")

    def _on_output(self):
        data = bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        for line in data.splitlines():
            if line.startswith("@@PROGRESS"):
                _, k, n, text = line.split(" ", 3)
                self.progress.setMaximum(int(n))
                self.progress.setValue(int(k))
                self.msg(text)
            elif line.startswith("@@WARNING"):
                self.msg("warning: " + line[10:])
            elif line.startswith("@@ERROR"):
                self.msg("ERROR: " + line[8:])
            elif "error" in line.lower() or "warning" in line.lower():
                self.msg("arch: " + line)

    def _on_finished(self, code, status):
        ok = code == 0 and status == QProcess.NormalExit
        self.proc = None
        self.btn_compute.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_view.setEnabled(ok)
        self.msg(f"<b>project saved: {self.last_project}</b>" if ok else f"computation failed (exit code {code})")

    def stop(self):
        if self.proc is not None:
            self.proc.kill()
            self.msg("computation stopped")

    def open_viewer(self, path=None):
        path = path or self.last_project
        if path:
            QProcess.startDetached(sys.executable, [os.path.join(HERE, "viewer.py"), path])

    def open_viewer_file(self):
        path = ui.open_file(self, "Open a project in the viewer", "Project (*.npz)", "project")
        if path:
            self.open_viewer(path)

    # ------------------------------------------------------------------ misc
    def msg(self, text):
        self.log.appendHtml(text)

    def error(self, text):
        self.msg(f"<span style='color:#e4307f'>{text}</span>")
        QMessageBox.warning(self, "Superposition builder", text)

    def closeEvent(self, ev):
        if self.proc is not None:
            if QMessageBox.question(self, "Quit", "A computation is running. Stop it and quit?") \
                    != QMessageBox.Yes:
                ev.ignore()
                return
            self.proc.kill()
            self.proc.waitForFinished(2000)
        self.vtk.Finalize()
        super().closeEvent(ev)


def main():
    app = QApplication(sys.argv)
    theme.apply(app)
    w = Builder(sys.argv[1] if len(sys.argv) > 1 else None)
    w.show()
    w.raise_()  # launched from a terminal, macOS leaves the window behind it
    w.activateWindow()
    w.vtk.Initialize()
    QTimer.singleShot(0, lambda: (scene.oblique_camera(w.ren), w.vtk.GetRenderWindow().Render()))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
