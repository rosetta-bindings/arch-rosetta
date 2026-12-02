# Fault activity — validation experiments

Synthetic validation of the coupling-corrected inversion of fault activity
(HDR, chapter 11, section *Validation*). Every script loads the freshly built
`arch` binding from `../../bindings/nanobind` (see `common.py`).

| script | experiment | output |
|---|---|---|
| `e1_coupling.py` | 1 — coupling error of Boolean and pairwise switching vs spacing (two parallel faults) | `e1_coupling.json` |
| `e2_e3_network.py` | 2 — recovery of a known active set (uncorrected / fixed point / enumeration); 3 — noise, data density, covariance vs bootstrap, failure modes | `e2_e3_network.json`, `.log` |
| `e3b_loading.py` | 3 — unknown loading: six unit loadings, alternating minimisation, near / mid / far observation sets | `e3b_loading.json`, `.log` |
| `e4_friction.py` | 4 — friction reading against Coulomb forward models: one fault, two faults (contrast), kinked fault | `e4_friction.json`, `.log` |
| `e5_natural.py` | C3 — the two intersecting faults of `s1.ts` (Gocad TSurf, attribute U dropped on load): coupling, recovery, friction | `e5_natural.json`, `.log` |
| `e6_corrected.py` | corrected friction reading (interaction term of eq. activity-residual) on 4b and C3, with fitted beta, true slip ratios, and the traction of the true slip as a check | `e6_corrected.json`, `.log` |
| `e7_linearised.py` | HDR ch. 12 — solve-free linearisations of friction (friction ignored, beta per fault, beta per element) against the Coulomb solve on C3, errors normalised by the true and by the frictionless response | `e7_linearised.json`, `.log` |
| `e8_frozen.py` | HDR ch. 12 — frozen-state-and-direction friction law (FunctionalTic; open / sliding / stuck all frozen): linearity, exactness at the reference, error vs rotation of the reference | `e8_frozen.json`, `.log` |
| `e9_iterated.py` | HDR ch. 12 — iterated frozen basis for stress inversion from surface displacements, start 30° off, mu 0.1–0.4, trust regions none / 30 % / 10 %; each case in its own process | `e9_iterated.json`, `.log` |
| `figures.py` | figures of experiments 1, 3, 4 the 3D setup (C1, kinked fault, C2), C3 and its recovered slip | `activity_*.pdf` (`-o` to choose the directory) |

```sh
python3 e1_coupling.py          # ~2 min
python3 e2_e3_network.py        # ~10 min (31-subset enumeration + 550 inversions, bases cached)
python3 e3b_loading.py          # ~15 min (UserRemote callbacks, single core)
python3 e4_friction.py          # ~5 min
python3 e5_natural.py [s1.ts]   # ~3 min
python3 e6_corrected.py          # ~5 min
python3 e7_linearised.py         # ~10 min
python3 e8_frozen.py             # ~25 min
python3 e9_iterated.py           # ~30 min (3 processes)
python3 figures.py -o ../../../../HDR/figures/ch11
```

Notes
- Frictionless runs (1–3) use a fixed normal; friction runs (4) use a free normal
  with a Coulomb TIC (arch ignores Coulomb when the normal is fixed), and their
  frictionless basis is Coulomb with mu = 0 under the same conditions.
- Pairwise terms `G_jk t_k` are obtained with a `UserRemote` that returns the
  remote stress on the triangles of fault k only (`Net(load_on=[k])`).
- Data are perturbation stress tensors (`Postprocess.setIncludeRemote(False)`,
  `stressFromSurface` per fault); experiment 3b uses total stress.
