# Superposition — real-time exploration of an Arch model

A two-phase Qt + VTK application:

1. **`builder.py` — model construction.** Faults (Gocad TSurf, OBJ/STL/PLY/VTP/VTK mesh, or
   generated faults with an elliptical or rectangular tipline and an optional curvature
   along strike and down dip), per-fault boundary conditions, material (E, ν, density), half-space,
   the loadings to superpose, and the observation grids (horizontal planes, vertical sections,
   3D volumes). *Compute & save* runs the **n basis simulations** and writes a project file
   (`.npz`) plus its definition (`.spec.json`, can be reopened in the builder).
2. **`viewer.py` — real-time exploration.** Load a project and change the remote orientation,
   the stress ratio, the magnitudes, the pressure in each fault and the thermal field. Every
   change takes only milliseconds (no BEM solve, and no `arch` binding needed): the viewer
   updates the faults, the coloured iso-contours on the planes, and the volume rendering or
   iso-surfaces on the 3D grids.

```bash
PY=~/.pyenv/versions/3.12.13/bin/python3      # the interpreter the arch binding was built for
$PY builder.py                                # opens on a demo model (3 curved, elliptical faults, 3 grids)
$PY viewer.py  project.npz

# headless
$PY core.py demo-spec demo.json
$PY core.py compute   demo.json demo.npz      # 9 simulations, ~70 s on 8 cores
$PY core.py info      demo.npz
$PY check_superposition.py demo.npz           # superposition vs. a direct re-solve
```

Requirements: the `arch` nanobind extension in `bindings/nanobind/` (phase 1 only), `numpy`,
`PySide6`, `vtk` (≥ 9).

## Why it works

With **linear** boundary conditions (each fault axis either traction-free `free` or
displacement-fixed `fixed`, no friction or inequality constraint), the BEM response is linear in
the loading, so any loading built from the bases below is **exactly** the weighted sum

    field(params) = Σ_k α_k(params) · field_k

of the stored unit simulations. `check_superposition.py` solves one combined loading directly
and compares the results: the relative mismatch is about 1e-5. That is the solver's own
convergence error, not a superposition error.

| basis | simulations | unit loading | weight α in the viewer |
|---|---|---|---|
| Andersonian gradient remote | 4 (`xx, xy, yy, zz`) | σ_ij = z | principal gradients (Pa/m) rotated by θ |
| uniform Andersonian remote (optional) | 4 | σ_ij = 1 Pa | −(principal magnitudes) rotated by θ |
| fault pressure, uniform | 1 per pressurized fault | normal traction +1 Pa | P0 |
| fault pressure, gradient (optional) | 1 per pressurized fault | normal traction = depth (Pa/m) | dP/dz |
| thermal | 2 | `arch.TemperatureField`, α = 1, ΔT = 1 and ΔT = depth | α(T0 − Tref), α·G |

Remote parameters (Anderson, compression positive in the text, negative in the tensors):
θ is the SHmax azimuth (clockwise from North = +y). R̄ ∈ [0, 3] selects the regime and the
ratio R = (S2 − S3)/(S1 − S3) (normal for [0, 1], strike-slip for [1, 2], reverse for [2, 3]).
Sv = ρ g depth, and the differential stress gradient is S1 − S3. The density can be changed in
the viewer. E and ν cannot: they are frozen in the project.

Thermal: σ = −E α (T − Tref)/(1 − 2ν) · I with T(z) = T0 + G·depth. α, T0, Tref and G can all be
changed in the viewer.

## Things to know

* **Pressure needs `Normal = free`.** A fluid pressure is a normal traction. A free normal axis
  also lets *compressive* loads interpenetrate the fault walls (negative opening), because
  contact is an inequality and cannot be superposed. For closed, frictionless shear faults use
  `Normal = fixed`, which means no pressure basis for that fault.
* Stored grid fields are **total** fields (remote + perturbation). Points next to a fault are
  singular, so the viewer's automatic colour range uses percentiles (*Auto range clip*).
* In a half-space, grid points above z = 0 are stored as NaN.
* The remote is a Python callback (`arch.UserRemote`), so use the single-threaded solvers.
  Grids are post-processed with `arch.ParallelPostprocess`, which evaluates the remote on the
  calling thread.
* Project file: `meta` (JSON: spec, bases, grids), `fault{i}_V/T`, `fault_burgers`
  `(nbases, ntri, 3)` in the local frame (normal, strike, dip), `grid{i}_points`, and
  `grid{i}_displ/stress` `(nbases, npts, 3|6)` stored as float32.

## Files

| file | role |
|---|---|
| `core.py` | spec, geometry, bases, `compute()`, `Project`, params → α, derived fields, CLI (no Qt/VTK) |
| `scene.py` | VTK helpers (datasets, colour maps, contours, volume rendering) |
| `ui.py` | collapsible sections, file dialogs (Qt's own, remembers the last folder per kind of file) |
| `theme.py`, `icons/` | dark Qt theme (stylesheet + palette) shared by both apps; VTK colours in `scene.py` |
| `builder.py` | phase 1 GUI; runs `core.py compute` in a subprocess so the GUI stays responsive |
| `viewer.py` | phase 2 GUI |
| `check_superposition.py` | exactness check of a project against a direct arch solve |
