# Changelog

## V5 VIP

### Visual
- Replaced blocky 2D interpolation display with high-resolution, masked contour rendering.
- Added smooth XYZ orthogonal slices, a section-based 3D view, and an interactive isosurface when the computed volume is complete.
- Added a geometric search ellipse / ellipsoid to neighborhood diagnostics.
- Added consistent high-resolution PNG figures to the export package.

### Geostatistical methods
- Added the Dowd robust median experimental variogram estimator.
- Added Matérn 3/2 and Matérn 5/2 covariance models with effective range normalized at 95% of the structured sill.
- Added Simple Kriging using the prepared-sample global mean; LOOCV recalculates that mean from each training fold.
- Added optional geometric anisotropy to the kriging distance metric.
- Added directional effective-range diagnostics, approximate major azimuth and minor/major range ratio.
- Added AICc/BIC supplementary model diagnostics and standardized cross-validation metrics.
- Added balanced 1D half-space, 2D sector and 3D octant neighborhood selection.
- Added data QC flags for IQR outliers and duplicate coordinate handling; no samples are silently removed.

### Project and reporting
- Added JSON project save/load.
- Added multi-sheet formatted Excel export.
- Added a self-contained printable HTML report with embedded high-resolution figures.
- Expanded ZIP export with CSV outputs, project JSON, workbook, report and figures.
- Added automated tests for the V5 numerical and reporting features.

### Scientific limitations
- This remains an independent implementation, not GS+ and not a claim of exact numerical parity with GS+.
- Directional range summaries are approximate diagnostics from the calculated azimuths, not a joint anisotropic covariance fit.
- Visual smoothing is render-only and does not modify the computed variogram or interpolation grid.
- Simple Kriging requires a finite-sill variogram; Linear models are not accepted.
