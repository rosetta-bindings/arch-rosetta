# Synthetic mixed-data slip inversion

A forward BEM model (40 km strike-slip fault with a 15° bend, half-space,
lithostatic + horizontal deviatoric remote stress) produces synthetic InSAR,
GPS, joint orientations, slickenlines and aftershock focal mechanisms, with
noise. The slip is then inverted from each family of data alone and from all of
them together, and compared with the true slip and with the observations.

```sh
python3 synthetic.py            # forward + 5 inversions at eps = 1 -> results.npz/.json (~5 min)
python3 sweep_eps.py            # same for eps = 0.1 ... 10        -> sweep_eps.json   (~25 min)
python3 sweep_case.py InSAR+GPS 0.1 10  # add one case to sweep_eps.json
python3 controls.py 0.3 1 3     # InSAR+GPS + each stress-derived dataset -> controls_<eps>.json
python3 focal_tests.py 200 1 0.3 1   # N focal mechanisms, both nodal planes (1) or plane known (0)
python3 focal_select.py 200 1   # nodal plane selected per event in an outer loop
python3 figures.py [-o DIR]     # synth_setup / synth_slip / synth_fit / synth_eps .png
```

Notes:

- Units: km and MPa, so the slip comes out in km (figures in m).
- InSAR is removed within 4 km of the trace (decorrelation); joints and
  slickenlines are measured 1-5 km from it, inside that gap.
- GPS components enter as three `SlipInsarData` sets with line of sight
  (1,0,0), (0,1,0), (0,0,1): `SlipGpsData` / `SlipDisplData` are not
  constructible from the python binding (`Vector3b` is not bound).
- Each dataset is weighted by 1/sigma^2 of its noise; orientation rows, whose
  residual is a stress, use sigma = angular noise x deviatoric stress.
- In the code, "slickenlines" are the striation data and "aftershocks" the
  focal mechanisms (labelled so in the figures).
- Do not use `SlipFocalMechanismData(..., bothPlanes=True)` for the nodal-plane
  ambiguity: Wallace-Bott on the fault plane does not imply Wallace-Bott on the
  auxiliary plane, so the second row biases the slip (worse than geodesy alone
  here). Select one plane per event instead (`focal_select.py`).
- The figures are used in `HDR/papers/slip-inv` (section "Synthetic test").
