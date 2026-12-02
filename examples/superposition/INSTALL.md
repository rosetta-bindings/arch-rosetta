# Superposition viewer

Real-time exploration of BEM models by linear superposition of precomputed basis simulations.

- `core.py`: headless core (no Qt, no VTK). Builds and computes projects.
- `viewer.py`: the interactive Qt + VTK viewer (uses `scene.py`, `theme.py`, `ui.py`).
- `demo.npz`: a precomputed demo project.

## Requirements

- **Python 3.12** (tested with 3.12.13)
- Python packages:

| Package   | Tested version | Used by               |
|-----------|----------------|-----------------------|
| `numpy`   | 2.5.1          | everything            |
| `PySide6` | 6.12.0         | `viewer.py` (Qt GUI)  |
| `vtk`     | 9.6.1          | `viewer.py` (3D rendering) |

`core.py compute` also needs the compiled `arch` extension (`arch*.so`), which it looks for in `../../bindings/nanobind/` relative to `core.py`. You only need it to compute new projects; viewing an existing `.npz` (such as `demo.npz`) works without it.

## Setup with pyenv (recommended)

Install [pyenv](https://github.com/pyenv/pyenv) and the [pyenv-virtualenv](https://github.com/pyenv/pyenv-virtualenv) plugin (on macOS: `brew install pyenv pyenv-virtualenv`), then:

```bash
# 1. Install Python 3.12
pyenv install 3.12

# 2. Create a dedicated virtualenv and pin it to this directory
pyenv virtualenv 3.12 superposition
pyenv local superposition        # writes .python-version

# 3. Install the packages
pip install --upgrade pip
pip install numpy PySide6 vtk
```

Without pyenv-virtualenv, use the standard `venv` module instead of step 2:

```bash
pyenv local 3.12
python -m venv .venv
source .venv/bin/activate
```

### Windows (pyenv-win)

pyenv does not run natively on Windows; use the [pyenv-win](https://github.com/pyenv-win/pyenv-win) port instead.
In **PowerShell**:

```powershell
# 1. Install pyenv-win
Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/pyenv-win/pyenv-win/master/pyenv-win/install-pyenv-win.ps1" -OutFile "./install-pyenv-win.ps1"; &"./install-pyenv-win.ps1"
```

If PowerShell refuses to run the script, first allow local scripts for your user with `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`. You can also install it with `pip install pyenv-win --target "$HOME\.pyenv"` or `choco install pyenv-win`.

Then **close and reopen PowerShell** so the new `PATH` is picked up, and check that it works with `pyenv --version`. If Windows still launches the Microsoft Store Python, turn off the `python.exe` / `python3.exe` entries in *Settings › Apps › Advanced app settings › App execution aliases*.

```powershell
# 2. Install Python 3.12 (pyenv-win needs an exact version; see `pyenv install --list`)
pyenv install 3.12.10
pyenv local 3.12.10              # writes .python-version

# 3. Create and activate a virtualenv (pyenv-win has no pyenv-virtualenv plugin)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 4. Install the packages
python -m pip install --upgrade pip
pip install numpy PySide6 vtk
```

## Usage

```bash
# Open the viewer on the demo project
python viewer.py demo.npz

# Describe a project
python core.py info demo.npz

# Create and compute a new project (needs the arch extension)
python core.py demo-spec demo.json
python core.py compute demo.json demo.npz
```
