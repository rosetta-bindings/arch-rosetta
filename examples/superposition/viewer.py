#!/usr/bin/env python3
# =============================================================================
#  Superposition — PHASE 2: real-time viewer
#
#  Load a project computed by builder.py (or `core.py compute`) and play with
#    * the Andersonian remote: SHmax azimuth theta, stress ratio R-bar (regime),
#      rock density (lithostatic Sv gradient), differential stress gradient,
#      and the uniform part if it was computed,
#    * the fluid pressure inside each fault (uniform and/or gradient),
#    * the thermal field: expansion coefficient, surface/reference temperature,
#      geothermal gradient.
#  Every change re-evaluates  field = sum_k alpha_k(params) field_k  (no BEM
#  solve, no arch needed) and updates the faults, the iso-contours on the
#  planar grids, and the volume rendering / iso-surfaces on the 3D grids.
#
#  Run:  python3 viewer.py project.npz
# =============================================================================

import copy
import json
import os
import sys
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
                               QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
                               QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter,
                               QVBoxLayout, QWidget)
from vtkmodules.vtkRenderingCore import vtkTextActor

import core
import scene
import theme
import ui


class ParamSlider(QWidget):
    """Label + slider + spin box, kept in sync; emits valueChanged(float)."""
    valueChanged = Signal(float)

    def __init__(self, label, lo, hi, value, step, decimals=2, unit="", scale=1.0, tip=""):
        super().__init__()
        self.lo, self.hi, self.step = lo, hi, step
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(2)
        self.label = QLabel(label)
        self.label.setToolTip(tip)
        self.label.setWordWrap(True)
        self.label.setMinimumWidth(60)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, int(round((hi - lo) / step)))
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setKeyboardTracking(False)
        if unit:
            self.spin.setSuffix(" " + unit)
        self.spin.setFixedWidth(118)
        self.slider.setMinimumWidth(60)
        g.setColumnStretch(0, 1)
        g.addWidget(self.label, 0, 0)
        g.addWidget(self.spin, 0, 1, Qt.AlignRight | Qt.AlignVCenter)
        g.addWidget(self.slider, 1, 0, 1, 2)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)
        self.setValue(value)

    def value(self):
        return self.spin.value()

    def setValue(self, v):
        self.spin.setValue(v)

    def _from_slider(self, i):
        v = self.lo + i * self.step
        if abs(v - self.spin.value()) > 0.5 * self.step:
            self.spin.blockSignals(True)
            self.spin.setValue(v)
            self.spin.blockSignals(False)
            self.valueChanged.emit(self.spin.value())

    def _from_spin(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(int(round((v - self.lo) / self.step)))
        self.slider.blockSignals(False)
        self.valueChanged.emit(v)


class GridView:
    """VTK pipeline of one observation grid."""

    def __init__(self, ren, g):
        self.g = g
        self.type = g["spec"]["type"]
        self.ds = scene.grid_dataset(g["points"], g["dims"], self.type)
        scene.set_scalars(self.ds, np.zeros(len(g["points"])))
        self.lut = scene.make_lut("Cool to warm", 0, 1)
        self.actors = []
        if self.type == "volume":
            self.outline = scene.actor_for(scene.outline(self.ds), theme.VTK_LINES)
            self.volume = scene.volume_for(self.ds, self.lut)
            self.iso = scene.contour(self.ds, [0.5])
            self.iso_actor = scene.actor_for(self.iso, lut=self.lut, opacity=0.55)
            ren.AddActor(self.outline)
            ren.AddVolume(self.volume)
            ren.AddActor(self.iso_actor)
        else:
            self.surf = scene.surface_filter(self.ds)
            self.surf_actor = scene.actor_for(self.surf, lut=self.lut)
            self.surf_actor.GetMapper().InterpolateScalarsBeforeMappingOn()
            self.lines = scene.contour(self.surf, [0.5])
            self.lines_actor = scene.actor_for(self.lines, (0.08, 0.08, 0.08))
            self.lines_actor.GetProperty().SetLineWidth(1.2)
            self.lines_actor.GetMapper().ScalarVisibilityOff()
            scene.lines_over_surface(self.surf_actor, self.lines_actor)
            ren.AddActor(self.surf_actor)
            ren.AddActor(self.lines_actor)

    def update(self, values, lut, levels, opts, visible):
        self.lut = lut
        vol_values = values
        if self.type == "volume" and not np.isfinite(values).all():
            vol_values = np.where(np.isfinite(values), values, lut.GetRange()[0])
        scene.set_scalars(self.ds, vol_values if self.type == "volume" else values)
        if self.type == "volume":
            mode = opts["volume_mode"]
            self.outline.SetVisibility(visible)
            self.volume.SetVisibility(visible and "Volume" in mode)
            self.iso_actor.SetVisibility(visible and "Iso" in mode)
            scene.update_volume_transfer(self.volume, lut, opts["opacity_mode"], opts["opacity"])
            scene.set_contour_values(self.iso, levels)
            m = self.iso_actor.GetMapper()
            m.SetLookupTable(lut)
            m.ScalarVisibilityOn()
            self.iso_actor.GetProperty().SetOpacity(opts["iso_opacity"])
        else:
            self.surf_actor.SetVisibility(visible and opts["show_surface"])
            self.surf_actor.GetMapper().SetLookupTable(lut)
            self.lines_actor.SetVisibility(visible and opts["show_lines"])
            scene.set_contour_values(self.lines, levels)


class Viewer(QMainWindow):
    def __init__(self, path=None):
        super().__init__()
        self.setWindowTitle("Look Up Geoscience Geomechanics")
        self.resize(1600, 1000)
        self.prj = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(10)
        self.timer.timeout.connect(self._update_now)
        self._recompute_needed = True

        self.vtk = scene.QVTKRenderWindowInteractor()
        self.ren = scene.new_renderer()
        self.vtk.GetRenderWindow().AddRenderer(self.ren)
        self.style = scene.trackball_interaction(self.vtk)
        self.marker = scene.orientation_widget(self.vtk)

        scroll = self.scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(320)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(scroll)
        split.addWidget(self.vtk)
        split.setStretchFactor(1, 1)
        split.setSizes([380, 1220])
        self.setCentralWidget(split)
        self._build_menu()
        self.statusBar()
        self.setAcceptDrops(True)
        self._empty_panel()
        if path:
            self.load(path)

    # ------------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, ev):
        if any(u.toLocalFile().lower().endswith(".npz") for u in ev.mimeData().urls()):
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        for u in ev.mimeData().urls():
            if u.toLocalFile().lower().endswith(".npz"):
                path = u.toLocalFile()
                QTimer.singleShot(0, lambda: self.load(path))
                break

    # ------------------------------------------------------------------ menu
    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        for text, slot, key in (("Open project…", self.open_project, QKeySequence.Open),
                                ("Load parameters…", self.load_params, None),
                                ("Save parameters…", self.save_params, QKeySequence.Save),
                                ("Save screenshot…", self.screenshot, None),
                                ("Quit", self.close, QKeySequence.Quit)):
            a = QAction(text, self)
            a.triggered.connect(ui.deferred(slot))
            if key is not None:
                a.setShortcut(key)
            m.addAction(a)
        v = self.menuBar().addMenu("&View")
        for text, slot in (("Reset camera", self.reset_camera), ("Top view", lambda: self.view("top")),
                           ("View from South", lambda: self.view("south")),
                           ("View from East", lambda: self.view("east"))):
            a = QAction(text, self)
            a.triggered.connect(slot)
            v.addAction(a)

    def open_project(self):
        path = ui.open_file(self, "Open a superposition project", "Project (*.npz);;All files (*)", "project")
        if path:
            self.load(path)

    # ------------------------------------------------------------------ load
    def load(self, path):
        """Load a project. On any failure the viewer goes back to its empty state
        (never half-built), so another file can be opened right away."""
        t0 = time.time()
        try:
            prj = core.Project(path)
        except Exception as e:
            self._load_failed(path, e)
            return
        old = self.prj
        try:
            self.prj = prj
            self.params = core.default_params(prj)
            for _, name, _, _ in prj.pressure_faults():
                self.params["pressure"][name] = dict(p0=0.0, pg=0.0)
            self._build_panel()
            self._build_scene()
            self._recompute_needed = True
            self._update_now()
        except Exception as e:
            self.prj = None
            self.ren.RemoveAllViewProps()
            self._empty_panel()
            self._load_failed(path, e)
            return
        del old
        self.setWindowTitle(f"Arch superposition — {os.path.basename(path)}")
        self.statusBar().showMessage(
            f"{path}: {prj.nbases} basis simulations, {sum(prj.meta['ntri'])} triangles, "
            f"{sum(len(g['points']) for g in prj.grids):,} grid points — loaded in {time.time() - t0:.2f} s")
        self.reset_camera()

    def _load_failed(self, path, err):
        self.statusBar().showMessage(f"cannot open {path}", 8000)
        QMessageBox.warning(self, "Viewer", f"Cannot open\n{path}\n\n{err}\n\n"
                                            "Expected a project (.npz) computed by builder.py or core.py compute.")

    # ------------------------------------------------------------------ panel
    def _new_panel(self):
        """Fresh panel widget (the previous one, with everything in it, is deleted)."""
        panel = QWidget()
        panel.setObjectName("panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        old = self.scroll.takeWidget()
        if old is not None:
            old.deleteLater()
        self.scroll.setWidget(panel)
        return lay

    def _empty_panel(self):
        lay = self._new_panel()
        lay.addStretch(1)
        msg = QLabel("No project loaded")
        msg.setAlignment(Qt.AlignCenter)
        msg.setStyleSheet("font-size: 16px; font-weight: 700;")
        lay.addWidget(msg)
        b = QPushButton("Open project…")
        b.setObjectName("primary")
        b.clicked.connect(ui.deferred(self.open_project))
        lay.addWidget(b)
        hint = QLabel("or drop a .npz file here")
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet(f"color: {theme.MUTED};")
        lay.addWidget(hint)
        lay.addStretch(2)

    def _param(self, form, key, label, lo, hi, step, decimals, unit, tip="", sub=None):
        src = self.params[sub] if sub else self.params
        w = ParamSlider(label, lo, hi, src[key], step, decimals, unit, tip=tip)

        def changed(v):
            (self.params[sub] if sub else self.params)[key] = v
            self.schedule(True)
        w.valueChanged.connect(changed)
        form.addWidget(w)
        self.widgets[(sub, key)] = w
        return w

    def _build_panel(self):
        L = self._new_panel()
        self.widgets = {}
        prj, kinds = self.prj, self.prj.kinds()

        if kinds & {"remote_grad", "remote_uni"}:
            box = ui.Section("Andersonian remote stress", key="remote")
            v = box.body
            self._param(v, "theta", "θ — azimuth of SHmax (from North, clockwise)", 0, 180, 1, 1, "°")
            self._param(v, "Rbar", "R̄ — stress ratio", 0, 3, 0.01, 2, "",
                        tip="[0,1] normal, [1,2] strike-slip, [2,3] reverse; R = (S2-S3)/(S1-S3)")
            self.regime = QLabel()
            v.addWidget(self.regime)
            if "remote_grad" in kinds:
                self._param(v, "rho", "ρ — rock density (Sv = ρ g depth)", 1000, 3500, 10, 0, "kg/m³")
                self._param(v, "dsg", "Differential stress gradient (S1 − S3)", 0, 40, 0.1, 1, "MPa/km")
            if "remote_uni" in kinds:
                self._param(v, "uni_v", "Uniform part: vertical stress Sv0", 0, 300, 0.5, 1, "MPa")
                self._param(v, "uni_d", "Uniform part: differential stress (S1 − S3)", 0, 300, 0.5, 1, "MPa")
            self.principal = QLabel()
            self.principal.setWordWrap(True)
            v.addWidget(self.principal)
            L.addWidget(box)

        pf = prj.pressure_faults()
        if pf:
            box = ui.Section("Fluid pressure in the faults", key="pressure")
            v = box.body
            self.link_pressure = QCheckBox("Same pressure in every fault")
            self.link_pressure.setChecked(True)
            v.addWidget(self.link_pressure)
            self.pressure_widgets = []
            for _, name, has_u, has_g in pf:
                if has_u:
                    w = ParamSlider(f"{name}: overpressure P0", -50, 150, 0.0, 0.1, 1, "MPa")
                    w.valueChanged.connect(lambda val, n=name: self._set_pressure(n, "p0", val))
                    v.addWidget(w)
                    self.pressure_widgets.append((name, "p0", w))
                if has_g:
                    w = ParamSlider(f"{name}: pressure gradient (hydrostatic ≈ 9.8)", 0, 30, 0.0, 0.1, 1,
                                    "MPa/km")
                    w.valueChanged.connect(lambda val, n=name: self._set_pressure(n, "pg", val))
                    v.addWidget(w)
                    self.pressure_widgets.append((name, "pg", w))
            L.addWidget(box)

        if "thermal_uni" in kinds:
            box = ui.Section("Thermal field  T(z) = T0 + G·depth", key="thermal")
            v = box.body
            th = self.params["thermal"]
            w = ParamSlider("α — thermal expansion", 0, 5, th["alpha"] * 1e5, 0.01, 2, "×1e-5 /°C")
            w.valueChanged.connect(lambda val: self._set_thermal("alpha", val * 1e-5))
            v.addWidget(w)
            self.widgets[("thermal", "alpha")] = w
            for key, label, lo, hi, step, unit in (("t_surf", "T0 — surface temperature", -20, 100, 0.5, "°C"),
                                                   ("t_ref", "Reference (stress-free) temperature", -20, 400, 0.5,
                                                    "°C"),
                                                   ("grad", "G — geothermal gradient", 0, 100, 0.5, "°C/km")):
                w = ParamSlider(label, lo, hi, th[key], step, 1, unit)
                w.valueChanged.connect(lambda val, k=key: self._set_thermal(k, val))
                v.addWidget(w)
                self.widgets[("thermal", key)] = w
            note = QLabel("<small>Constrained thermal stress σ = −E α (T − Tref) / (1 − 2ν) · I</small>")
            note.setWordWrap(True)
            v.addWidget(note)
            L.addWidget(box)

        L.addWidget(self._display_box())

        row = QHBoxLayout()
        b = QPushButton("Reset parameters")
        b.clicked.connect(self.reset_params)
        row.addWidget(b)
        b = QPushButton("Reset camera")
        b.clicked.connect(self.reset_camera)
        row.addWidget(b)
        L.addLayout(row)

        box = ui.Section("Weights α and field ranges", expanded=False, key="info")
        self.info = QPlainTextEdit()
        self.info.setReadOnly(True)
        self.info.setMinimumHeight(200)
        self.info.setLineWrapMode(QPlainTextEdit.NoWrap)
        box.body.addWidget(self.info)
        L.addWidget(box)
        L.addStretch(1)

    # small widget factories (every change only refreshes the display)
    def _combo(self, items, cur=None):
        c = QComboBox()
        c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        c.setMinimumContentsLength(8)
        c.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        c.addItems(items)
        if cur:
            c.setCurrentText(cur)
        c.currentIndexChanged.connect(lambda *_: self.schedule(False))
        return c

    def _check(self, text, on=True):
        c = QCheckBox(text)
        c.setChecked(on)
        c.toggled.connect(lambda *_: self.schedule(False))
        return c

    def _spin(self, lo, hi, v, dec=3, step=1.0):
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setDecimals(dec)
        w.setSingleStep(step)
        w.setValue(v)
        w.setKeyboardTracking(False)
        w.setMinimumWidth(70)  # do not size from the range's widest text
        w.valueChanged.connect(lambda *_: self.schedule(False))
        return w

    def _ispin(self, lo, hi, v):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setValue(v)
        w.valueChanged.connect(lambda *_: self.schedule(False))
        return w

    @staticmethod
    def _form(layout):
        f = QFormLayout()
        f.setRowWrapPolicy(QFormLayout.WrapLongRows)
        f.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        layout.addLayout(f)
        return f

    def _color_controls(self, f, fields, field, cmap, clip, levels, levels_label="Iso-contour levels",
                        bands=True, lines=True, signed=()):
        """Field, colour map and range widgets of one display group."""
        c = dict(field=self._combo(fields, field), cmap=self._combo(scene.COLORMAPS, cmap))
        f.addRow("Field", c["field"])
        f.addRow("Colour map", c["cmap"])
        c["auto"] = self._check("Automatic range")
        c["symmetric"] = self._check("Symmetric about 0", field in signed)
        f.addRow(c["auto"], c["symmetric"])
        c["clip"] = self._spin(0, 20, clip, 1, 0.5)
        c["clip"].setSuffix(" %")
        c["clip"].setToolTip("Automatic range from the [p, 100-p] percentiles (singular values near fault tips)")
        f.addRow("Auto range clip", c["clip"])
        c["vmin"], c["vmax"] = self._spin(-1e9, 1e9, 0.0, 4), self._spin(-1e9, 1e9, 1.0, 4)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(c["vmin"])
        h.addWidget(c["vmax"])
        f.addRow("Range (min, max)", row)
        c["levels"] = self._ispin(1 if not bands else 2, 100, levels)
        f.addRow(levels_label, c["levels"])
        if bands or lines:
            c["bands"] = self._check("Discrete colour bands", bands)
            c["lines"] = self._check("Contour lines", lines)
            f.addRow(c["bands"], c["lines"])
        # signed fields (e.g. opening, strike slip) default to a symmetric scale
        c["field"].currentTextChanged.connect(lambda t: c["symmetric"].setChecked(t in signed))
        return c

    def _display_box(self):
        box = ui.Section("Display", key="display")
        d = self.disp = {}
        types = {g["spec"]["type"] for g in self.prj.grids}

        sub = ui.Section("Faults", key="display/faults", level=2)
        box.body.addWidget(sub)
        f = self._form(sub.body)
        d["fault_show"] = self._check("Show faults")
        d["fault_edges"] = self._check("Mesh edges", False)
        f.addRow(d["fault_show"], d["fault_edges"])
        d["fault"] = self._color_controls(f, core.FAULT_FIELDS, "Shear slip |s|", "Viridis", clip=0.0, levels=10,
                                          signed=("Opening (normal)", "Strike slip", "Dip slip"))
        d["fault_smooth"] = self._check("Smooth (interpolated at the vertices)", True)
        f.addRow(d["fault_smooth"])

        d["grid_visible"] = {}
        if types & {"hplane", "vplane"}:
            sub = ui.Section("Planar grids", key="display/planes", level=2)
            box.body.addWidget(sub)
            f = self._form(sub.body)
            d["plane"] = self._color_controls(f, core.GRID_FIELDS, core.GRID_FIELDS[0], "Cool to warm",
                                              clip=2.0, levels=15)
            d["show_surface"] = self._check("Coloured planes")
            f.addRow(d["show_surface"])
            for g in self.prj.grids:
                if g["spec"]["type"] != "volume":
                    d["grid_visible"][g["name"]] = self._check(f"{g['name']}  [{g['spec']['type']}]")
                    f.addRow(d["grid_visible"][g["name"]])

        if "volume" in types:
            sub = ui.Section("Volume grids", key="display/volumes", level=2)
            box.body.addWidget(sub)
            f = self._form(sub.body)
            d["volume"] = self._color_controls(f, core.GRID_FIELDS, core.GRID_FIELDS[0], "Cool to warm",
                                               clip=2.0, levels=4, levels_label="Iso-surfaces",
                                               bands=False, lines=False)
            d["volume_mode"] = self._combo(["Volume", "Iso-surfaces", "Volume + Iso-surfaces", "Outline only"])
            f.addRow("Show", d["volume_mode"])
            d["opacity_mode"] = self._combo(["V-shape", "Ramp up", "Ramp down", "Uniform"])
            f.addRow("Volume opacity", d["opacity_mode"])
            d["opacity"] = self._spin(0.0, 1.0, 0.3, 2, 0.05)
            f.addRow("Max opacity", d["opacity"])
            d["iso_opacity"] = self._spin(0.05, 1.0, 0.5, 2, 0.05)
            f.addRow("Iso-surface opacity", d["iso_opacity"])
            for g in self.prj.grids:
                if g["spec"]["type"] == "volume":
                    d["grid_visible"][g["name"]] = self._check(f"{g['name']}  [volume]")
                    f.addRow(d["grid_visible"][g["name"]])
        return box

    def _set_pressure(self, name, key, val):
        self.params["pressure"].setdefault(name, dict(p0=0.0, pg=0.0))[key] = val
        if self.link_pressure.isChecked():
            for n, k, w in self.pressure_widgets:
                if k == key and n != name:
                    w.blockSignals(True)
                    w.setValue(val)
                    w.blockSignals(False)
                    self.params["pressure"].setdefault(n, dict(p0=0.0, pg=0.0))[k] = val
        self.schedule(True)

    def _set_thermal(self, key, val):
        self.params["thermal"][key] = val
        self.schedule(True)

    # ------------------------------------------------------------------ scene
    def _build_scene(self):
        ren = self.ren
        ren.RemoveAllViewProps()
        V = np.concatenate([f["V"] for f in self.prj.faults])
        off, T = 0, []
        for f in self.prj.faults:
            T.append(f["T"] + off)
            off += len(f["V"])
        T = np.concatenate(T)
        self.fault_pd = scene.triangles_polydata(V, T)
        # cell -> vertex averaging (area weighted), for smooth colours and contours
        A = 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
        self._fault_T, self._fault_A = T, A
        self._fault_W = np.bincount(T.ravel(), weights=np.repeat(A, 3), minlength=len(V))
        self._fault_W[self._fault_W == 0] = 1.0
        scene.set_scalars(self.fault_pd, np.zeros(len(T)), cell=True)
        scene.set_scalars(self.fault_pd, np.zeros(len(V)))
        lut = scene.make_lut("Viridis", 0, 1)
        self.fault_actor = scene.actor_for(self.fault_pd, lut=lut, cell=True)
        self.fault_lines = scene.contour(self.fault_pd, [0.5])
        self.fault_lines_actor = scene.actor_for(self.fault_lines, (0.05, 0.05, 0.05))
        self.fault_lines_actor.GetProperty().SetLineWidth(1.6)
        self.fault_lines_actor.GetMapper().ScalarVisibilityOff()
        scene.lines_over_surface(self.fault_actor, self.fault_lines_actor)
        ren.AddActor(self.fault_actor)
        ren.AddActor(self.fault_lines_actor)
        self.grid_views = [GridView(ren, g) for g in self.prj.grids]

        # one colour bar per display group, stacked top-down at the right
        self.bars = {k: scene.scalar_bar("", lut, 0.91) for k in ("fault", "plane", "volume")}
        for b in self.bars.values():
            ren.AddActor2D(b)
        self.text = vtkTextActor()
        self.text.GetTextProperty().SetFontSize(14)
        self.text.GetTextProperty().SetColor(*theme.VTK_TEXT)
        self.text.SetDisplayPosition(180, 12)
        ren.AddActor2D(self.text)

        b = list(self.fault_pd.GetBounds())
        for g in self.prj.grids:
            P = g["points"]
            lo, hi = P.min(axis=0), P.max(axis=0)
            b = [min(b[0], lo[0]), max(b[1], hi[0]), min(b[2], lo[1]), max(b[3], hi[1]),
                 min(b[4], lo[2]), max(b[5], hi[2])]
        self.bounds = b
        ren.AddActor(scene.cube_axes(ren, b))

    # ------------------------------------------------------------------ update
    def schedule(self, recompute):
        self._recompute_needed |= recompute
        self.timer.start()

    def _update_now(self):
        if self.prj is None:
            return
        t0 = time.time()
        if self._recompute_needed:
            self.alpha = core.alpha_from_params(self.prj.bases, self.prj.faults, self.params)
            self.fb, self.gs = self.prj.superpose(self.alpha)
            self._recompute_needed = False
        t_sup = time.time() - t0
        self._refresh_display()
        self.vtk.GetRenderWindow().Render()
        self._refresh_info(t_sup, time.time() - t0)

    def _range(self, c, values):
        """(lo, hi) of a display group: automatic (percentiles, maybe symmetric) or manual."""
        if c["auto"].isChecked():
            pool = [v for v in values if v.size] or [np.zeros(1)]
            lo, hi = scene.robust_range(np.concatenate(pool), c["clip"].value())
            if c["symmetric"].isChecked():
                m = max(abs(lo), abs(hi))
                lo, hi = -m, m
            for w, val in ((c["vmin"], lo), (c["vmax"], hi)):
                w.blockSignals(True)
                w.setValue(val)
                w.blockSignals(False)
            return lo, hi
        return c["vmin"].value(), c["vmax"].value()

    @staticmethod
    def _lut(c, lo, hi):
        n = c["levels"].value()
        banded = "bands" in c and c["bands"].isChecked()
        return scene.make_lut(c["cmap"].currentText(), lo, hi, n=n if banded else 256)

    @staticmethod
    def _levels(n, lo, hi):
        """n bands -> the n-1 inner boundaries (contour lines between colour bands)."""
        return np.linspace(lo, hi, n + 1)[1:-1] if n > 1 else [0.5 * (lo + hi)]

    def _refresh_display(self):
        d = self.disp
        shown = {}

        # faults
        c = d["fault"]
        fname = c["field"].currentText()
        fv = core.fault_field(fname, self.fb)
        T, A = self._fault_T, self._fault_A
        fp = np.bincount(T.ravel(), weights=np.repeat(fv * A, 3), minlength=len(self._fault_W)) / self._fault_W
        lo, hi = self._range(c, [fv] if not d["fault_smooth"].isChecked() else [fp])
        lut = self._lut(c, lo, hi)
        scene.set_scalars(self.fault_pd, fv, cell=True)
        scene.set_scalars(self.fault_pd, fp)
        m = self.fault_actor.GetMapper()
        m.SetLookupTable(lut)
        if d["fault_smooth"].isChecked():
            m.SetScalarModeToUsePointData()
            m.InterpolateScalarsBeforeMappingOn()
        else:
            m.SetScalarModeToUseCellData()
        show = d["fault_show"].isChecked()
        self.fault_actor.SetVisibility(show)
        p = self.fault_actor.GetProperty()
        p.SetEdgeVisibility(d["fault_edges"].isChecked())
        p.SetEdgeColor(0.2, 0.2, 0.2)
        scene.set_contour_values(self.fault_lines, self._levels(c["levels"].value(), lo, hi))
        self.fault_lines_actor.SetVisibility(show and c["lines"].isChecked())
        shown["fault"] = (show, lut, f"{fname.split(' (')[0]} (m)")

        # planar and volume grids: one colour scale per group
        self.grid_values = [None] * len(self.prj.grids)
        for kind in ("plane", "volume"):
            if kind not in d:
                continue
            c = d[kind]
            gname = c["field"].currentText()
            idx = [i for i, g in enumerate(self.prj.grids) if (g["spec"]["type"] == "volume") == (kind == "volume")]
            values = {i: core.grid_field(gname, *self.gs[i]) for i in idx}
            vis = {i: d["grid_visible"][self.prj.grids[i]["name"]].isChecked() for i in idx}
            for i in idx:
                self.grid_values[i] = (gname, values[i])
            lo, hi = self._range(c, [values[i] for i in idx if vis[i]] or list(values.values()))
            lut = self._lut(c, lo, hi)
            if kind == "plane":
                opts = dict(show_lines=c["lines"].isChecked(), show_surface=d["show_surface"].isChecked())
                levels = self._levels(c["levels"].value(), lo, hi)
            else:
                opts = dict(volume_mode=d["volume_mode"].currentText(), opacity_mode=d["opacity_mode"].currentText(),
                            opacity=d["opacity"].value(), iso_opacity=d["iso_opacity"].value())
                levels = np.linspace(lo, hi, c["levels"].value() + 2)[1:-1]
            for i in idx:
                self.grid_views[i].update(values[i], lut, levels, opts, vis[i])
            shown[kind] = (any(vis.values()), lut, f"{gname.split(' (')[0]} ({core.field_unit(gname)})")

        # colour bars: visible groups stacked from the top
        y, h = 0.68, 0.27
        for key, bar in self.bars.items():
            on, lut, title = shown.get(key, (False, None, ""))
            bar.SetVisibility(on)
            if on:
                bar.SetLookupTable(lut)
                bar.SetTitle(title)
                bar.SetPosition(0.91, y)
                bar.SetHeight(h)
                y -= h + 0.04

        # overlay
        txt = []
        kinds = self.prj.kinds()
        P = self.params
        if kinds & {"remote_grad", "remote_uni"}:
            reg = core.regime(P["Rbar"])
            txt.append(f"theta = {P['theta']:.0f} deg   R = {P['Rbar']:.2f} ({reg})")
            if hasattr(self, "regime"):
                self.regime.setText(f"Regime: <b>{reg}</b>")
                self._principal_text()
        if "thermal_uni" in kinds:
            th = P["thermal"]
            txt.append(f"T = {th['t_surf']:.0f} C + {th['grad']:.0f} C/km x depth, Tref = {th['t_ref']:.0f} C, "
                       f"alpha = {th['alpha']:.2e}")
        if P["pressure"]:
            pv = [v["p0"] for v in P["pressure"].values()]
            txt.append(f"P0 = {min(pv):.1f}…{max(pv):.1f} MPa" if min(pv) != max(pv) else f"P0 = {pv[0]:.1f} MPa")
        self.text.SetInput("\n".join(txt))

    def _principal_text(self):
        P = self.params
        lines = []
        if "remote_grad" in self.prj.kinds():
            Sh, SH, Sv = core.anderson_magnitudes(P["Rbar"], P["rho"] * core.G_ACC / 1e3, P["dsg"])
            lines.append(f"gradients (MPa/km, compression +): Sh = {Sh:.1f}, SH = {SH:.1f}, Sv = {Sv:.1f}")
            if Sh < 0:
                lines.append("<span style='color:#e4307f'>Sh &lt; 0: horizontal tension</span>")
        if "remote_uni" in self.prj.kinds():
            Sh, SH, Sv = core.anderson_magnitudes(P["Rbar"], P["uni_v"], P["uni_d"])
            lines.append(f"uniform (MPa): Sh = {Sh:.1f}, SH = {SH:.1f}, Sv = {Sv:.1f}")
        self.principal.setText("<small>" + "<br>".join(lines) + "</small>")

    def _refresh_info(self, t_sup, t_all):
        lines = [f"{b['name']:14s} {a: .5e}" for b, a in zip(self.prj.bases, self.alpha)]
        lines.append("")
        for g, gv in zip(self.prj.grids, self.grid_values):
            if gv is None:
                continue
            gname, v = gv
            f = v[np.isfinite(v)]
            if f.size:
                lines.append(f"{g['name'][:14]:14s} {gname[:10]}: {f.min(): .4g} … {f.max(): .4g}")
        fname = self.disp["fault"]["field"].currentText()
        fv = core.fault_field(fname, self.fb)
        lines.append(f"{'faults':14s} {fname[:10]}: {fv.min(): .4g} … {fv.max(): .4g} m")
        lines.append("")
        lines.append(f"superposition {1e3 * t_sup:.1f} ms, total update {1e3 * t_all:.1f} ms")
        self.info.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------ params I/O
    def _push_params_to_widgets(self):
        for (sub, key), w in self.widgets.items():
            w.blockSignals(True)
            v = self.params[sub][key] if sub else self.params[key]
            w.setValue(v * 1e5 if (sub, key) == ("thermal", "alpha") else v)
            w.blockSignals(False)
        for name, key, w in getattr(self, "pressure_widgets", []):
            w.blockSignals(True)
            w.setValue(self.params["pressure"].get(name, {}).get(key, 0.0))
            w.blockSignals(False)
        self.schedule(True)

    def reset_params(self):
        self.params = core.default_params(self.prj)
        for _, name, _, _ in self.prj.pressure_faults():
            self.params["pressure"][name] = dict(p0=0.0, pg=0.0)
        self._push_params_to_widgets()

    def save_params(self):
        if self.prj is None:
            return
        path = ui.save_file(self, "Save parameters", "params.json", "JSON (*.json)", "params", ".json")
        if path:
            with open(path, "w") as fh:
                json.dump(dict(params=self.params, alpha=list(map(float, self.alpha)),
                               bases=[b["name"] for b in self.prj.bases]), fh, indent=2)

    def load_params(self):
        if self.prj is None:
            return
        path = ui.open_file(self, "Load parameters", "JSON (*.json)", "params")
        if path:
            try:
                with open(path) as fh:
                    p = json.load(fh)["params"]
            except Exception as e:
                QMessageBox.warning(self, "Viewer", f"Cannot read parameters from\n{path}\n\n{e}")
                return
            base = core.default_params(self.prj)
            base.update({k: v for k, v in p.items() if k not in ("thermal", "pressure")})
            base["thermal"].update(p.get("thermal", {}))
            base["pressure"] = copy.deepcopy(self.params["pressure"])
            base["pressure"].update(p.get("pressure", {}))
            self.params = base
            self._push_params_to_widgets()

    # ------------------------------------------------------------------ camera
    def reset_camera(self):
        scene.oblique_camera(self.ren)
        self.vtk.GetRenderWindow().Render()

    def view(self, which):
        cam = self.ren.GetActiveCamera()
        fp = np.array(cam.GetFocalPoint())
        d = cam.GetDistance()
        if which == "top":
            cam.SetPosition(*(fp + [0, 0, d]))
            cam.SetViewUp(0, 1, 0)
        elif which == "south":
            cam.SetPosition(*(fp + [0, -d, 0]))
            cam.SetViewUp(0, 0, 1)
        else:
            cam.SetPosition(*(fp + [d, 0, 0]))
            cam.SetViewUp(0, 0, 1)
        self.ren.ResetCamera()
        self.vtk.GetRenderWindow().Render()

    def screenshot(self):
        path = ui.save_file(self, "Save screenshot", "view.png", "PNG (*.png)", "screenshot", ".png")
        if not path:
            return
        from vtkmodules.vtkIOImage import vtkPNGWriter
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
        w2i = vtkWindowToImageFilter()
        w2i.SetInput(self.vtk.GetRenderWindow())
        w2i.SetScale(2)
        w2i.ReadFrontBufferOff()
        w2i.Update()
        wr = vtkPNGWriter()
        wr.SetFileName(path)
        wr.SetInputConnection(w2i.GetOutputPort())
        wr.Write()
        self.statusBar().showMessage(f"saved {path}", 5000)

    def closeEvent(self, ev):
        self.vtk.Finalize()
        super().closeEvent(ev)


def main():
    app = QApplication(sys.argv)
    theme.apply(app)
    w = Viewer(sys.argv[1] if len(sys.argv) > 1 else None)
    w.show()
    w.vtk.Initialize()
    if w.prj is not None:
        QTimer.singleShot(0, w.reset_camera)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
