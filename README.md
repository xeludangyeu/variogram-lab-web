# VARIOGRAM LAB WEB

**Public Web Edition · VARIOGRAM LAB V4.1 engine · Hybrid scientific interface**

A browser-based geostatistics workspace for experimental variography, AutoFit,
anisotropy diagnostics, kriging/IDW, 1D depth profiles, 2D maps, XYZ 3D volumes,
spatial trends, neighborhood search, and cross-validation.

> This is an independent implementation. It is not GS+ software and does not
> claim byte-for-byte equivalence with undocumented GS+ algorithms or defaults.

## Interface

The selected **Hybrid** design combines:
- Dark navy navigation/sidebar.
- Light scientific workspace with white analytical panels.
- Wide, interactive Plotly charts.
- Consistent typography, metric cards, and responsive tabs.
- Separate estimate and uncertainty displays.
- Smooth contour rendering for visualization only; numerical values are not altered.

## Main workflow

1. Upload `.DAT`/GeoEAS, `.LAS`, `.CSV`, `.TSV`, or `.XLSX`.
2. Select the data dimension: 1D Depth, 2D XY, or true 3D XYZ.
3. Explicitly map coordinate columns and the property variable.
4. Calculate experimental isotropic and directional variograms.
5. Compare five candidate models: Linear, Spherical, Exponential, Gaussian, and Pure Nugget.
6. Review AutoFit metrics and warnings; optionally apply a manual fit.
7. Inspect anisotropy, kriging/IDW maps or XYZ volume, trend, and search neighborhood.
8. Run leave-one-out cross-validation and download the result ZIP.

## Run locally on Windows

Install Python 3.11 or newer and Git for Windows.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`.

If PowerShell blocks environment activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Deploy from a public GitHub repository

1. Create an empty **Public** repository named `variogram-lab-web` on GitHub.
2. Extract this ZIP and open the `VARIOGRAM_LAB_WEB` folder in VS Code.
3. Run the Git commands in `DEPLOY_GITHUB_VI.md`.
4. Connect the repository to [Streamlit Community Cloud](https://share.streamlit.io/).
5. Set the main file path to `streamlit_app.py` and deploy.

GitHub stores source code and history. Streamlit Community Cloud runs the Python app.
GitHub Pages alone cannot execute this Python backend.

## Included automated checks

Run:

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m py_compile streamlit_app.py variogram_core.py visual_v4.py las_join_wellpath.py
```

The V4.1 numerical-engine suite contains 36 unit tests, using synthetic public fixtures.
The engine suite is run before packaging. The full hosted Streamlit UI still needs a
browser smoke test after deployment.

## Scientific and engineering notes

- Porosity and permeability are property variables, not spatial coordinates.
- True 3D interpolation requires actual X, Y, and Z coordinates. The app does not
  fabricate a Z coordinate from a property column.
- A model sill, sample variance, and empirical plateau candidate are different
  quantities and are shown separately.
- AutoFit ranks models using the selected objective; inspect RSS/objective, R²,
  lag support, parameter warnings, and geological plausibility together.
- A stable-looking curve does not by itself prove stationarity or isotropy.
- Visual smoothing changes display rendering only. It does not change empirical
  semivariances, fitted parameters, kriging estimates, or cross-validation values.
- Confirm units, coordinate reference system, vertical convention, duplicate
  handling, missing-value codes, and variogram assumptions before interpreting results.
- Larger XYZ grids and large pair counts can require substantial server memory/time.

## Public deployment and data privacy

This repository is prepared for public source-code sharing and includes only synthetic
examples and a blank wellpath template. **Do not commit real well, core, LAS, survey,
customer, or reservoir data to a public repository.**

A public Streamlit deployment can be opened by anyone who has the app URL. Do not
upload confidential or restricted datasets unless the data owner and your organization
explicitly approve that hosting arrangement. The app does not provide user accounts,
role-based access, or a persistent private data store.

No `LICENSE` file is included. Public visibility lets people view the repository but
does not automatically grant permission to reuse or redistribute the code. Choose a
license deliberately if you want to permit reuse.

## Project structure

```text
VARIOGRAM_LAB_WEB/
├── .github/workflows/tests.yml
├── .streamlit/config.toml
├── examples/
├── tests/
├── streamlit_app.py
├── variogram_core.py
├── visual_v4.py
├── las_join_wellpath.py
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── DEPLOY_GITHUB_VI.md
```
