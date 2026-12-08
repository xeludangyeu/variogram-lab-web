# Changelog

## Distribution QC
- Added before/after histograms and Q–Q plots, Shapiro–Wilk, D’Agostino, skewness and excess kurtosis; compare eligible transformations and apply explicitly from QC. Added Box–Cox, Yeo–Johnson, log1p, cube root, asinh and bounded logit. Preserve raw values, export parameters, label transformed scale, and independently transform both co-kriging properties. Adaptive-transform validation remains conditional, not fully nested.


## Grid resolution diagnostics
- Added physical spacing inputs, actual grid spacing, sample/well grid preview, and coarse-to-fine sensitivity with timing and common-domain RMSE/MAE for ordinary interpolation and co-kriging. The finest grid is a numerical reference, not ground truth.


## V5 VIP

### 3D neighborhood hotfix (2026-12-06)
- Fixed the XYZ search-neighborhood crash caused by passing a NumPy boolean scalar to Plotly `Scatter3d.showlegend`; the legend flag is now explicitly converted to a native Python `bool`.
- Added a regression test that constructs the 3D ellipsoid traces using the installed Plotly validator.


### Visual diagnostics
- Added high-resolution, masked contour rendering for 2D interpolation.
- Added smooth XYZ orthogonal slices and a section-based 3D volume renderer.
- Added interactive XYZ isosurfaces when the calculated volume is complete.
- Added directional continuity rose, spatial trend residual diagnostics, and anisotropic search ellipses/ellipsoids.
- Added high-resolution figures to the export package.

### Geostatistical methods
- Added Dowd robust median experimental variogram estimation.
- Added Matérn 3/2 and Matérn 5/2 models, normalized to 95% structured sill at the reported effective range.
- Added Simple Kriging using a known global mean from the prepared sample set; LOOCV recalculates the mean from each training fold.
- Added optional geometric anisotropy to the Kriging distance metric.
- Added directional effective-range summaries and approximate major azimuth / minor-to-major range ratio.
- Added AICc/BIC supplementary model diagnostics and standardized cross-validation metrics.
- Added balanced 1D half-space, 2D sector, and 3D octant neighborhood selection.
- Added data-quality flags for IQR outliers and duplicate locations; samples are not silently removed.

### Project and reporting
- Added JSON project save/load.
- Added formatted multi-sheet Excel workbook export.
- Added a self-contained printable HTML report with embedded figures.
- Expanded ZIP export with project JSON, summary, CSV files, Excel workbook, HTML report and high-resolution figures.
- Added automated tests for V5 numerical, neighborhood, reporting and empty-workspace Streamlit smoke features.

### Scientific limitations
- This is an independent implementation, not GS+ software and not a claim of exact numerical parity with GS+.
- Directional range summaries are approximate diagnostics from the sampled azimuths, not a jointly fitted anisotropic covariance model.
- Visual smoothing affects rendering only and does not modify computed variograms or interpolation estimates.
- Simple Kriging requires a finite-sill variogram; Linear models are not accepted.
