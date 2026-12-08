"""Two-variable ordinary cokriging with a positive-definite exponential LMC."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import least_squares
from scipy.spatial import cKDTree, Delaunay
from scipy.spatial.distance import cdist

from variogram_core import _metric_coords

CURVES = ((0, 0), (1, 1), (0, 1))
PAIR_LIMIT = 500_000


def prepare(frame, axes, properties, missing, log_second=False, group=None):
    columns = list(axes) + list(properties)
    if len(set(columns)) != len(columns):
        raise ValueError('Mỗi tọa độ và mỗi thuộc tính phải dùng một cột riêng.')
    clean = frame[columns].apply(pd.to_numeric, errors='coerce').replace(
        [*missing, np.inf, -np.inf], np.nan)
    clean = clean.dropna(subset=axes).dropna(subset=properties, how='all').copy()
    if log_second:
        values = clean[properties[1]]
        if (values <= 0).any():
            raise ValueError('log10 yêu cầu mọi giá trị hợp lệ của thuộc tính thứ hai lớn hơn 0.')
        clean[properties[1]] = np.log10(values)
    grouped = clean.groupby(axes, sort=True)
    means = grouped[list(properties)].mean()
    groups = None
    if group is not None:
        ids = frame.loc[clean.index, group]
        clean['_cv_group'] = ids.astype('string').str.strip().replace('', pd.NA)
        if clean['_cv_group'].isna().any() or (clean.groupby(axes)['_cv_group'].nunique() > 1).any():
            raise ValueError('Mỗi tọa độ cần một mã giếng duy nhất để kiểm định theo giếng.')
        groups = clean.groupby(axes, sort=True)['_cv_group'].first().to_numpy(dtype=str)
    coords = means.index.to_frame(index=False).to_numpy(dtype=float)
    values = means.to_numpy(dtype=float)
    if len(coords) < 6 or np.linalg.matrix_rank(coords - coords.mean(axis=0)) < len(axes):
        raise ValueError('Hình học chưa đủ để tạo lưới. Kiểm tra cột XYZ hoặc chuyển sang XY nếu mẫu đồng phẳng.')
    if np.isfinite(values).all(axis=1).sum() < 6:
        raise ValueError('Cần ít nhất 6 vị trí đo đồng thời hai thuộc tính để ước lượng variogram chéo.')
    return coords, values, groups, len(clean) - len(coords)


def empirical(coords, values, cutoff, bins):
    """Sample unordered pairs once per support, retaining single-property locations."""
    rows = []
    for curve, (a, b) in enumerate(CURVES):
        available = np.isfinite(values[:, a]) & np.isfinite(values[:, b])
        x, v = coords[available], values[available]
        n = len(x)
        total = n * (n - 1) // 2
        if total <= PAIR_LIMIT:
            i, j = np.triu_indices(n, 1)
        else:
            ids = np.random.default_rng(42).choice(total, size=PAIR_LIMIT, replace=False)
            starts = np.arange(n, dtype=np.int64) * (2 * n - np.arange(n) - 1) // 2
            i = np.searchsorted(starts, ids, side='right') - 1
            j = ids - starts[i] + i + 1
        h = np.linalg.norm(x[i] - x[j], axis=1)
        valid = (h > 0) & (h <= cutoff)
        h, i, j = h[valid], i[valid], j[valid]
        lag = np.minimum((h * bins / cutoff).astype(int), bins - 1)
        gamma = 0.5 * (v[i, a] - v[j, a]) * (v[i, b] - v[j, b])
        count = np.bincount(lag, minlength=bins)
        distance_sum = np.bincount(lag, weights=h, minlength=bins)
        gamma_sum = np.bincount(lag, weights=gamma, minlength=bins)
        for k in np.flatnonzero(count):
            rows.append((curve, k + 1, distance_sum[k]/count[k], gamma_sum[k]/count[k], count[k]))
    return pd.DataFrame(rows, columns=['curve', 'bin', 'distance', 'gamma', 'pairs'])


@dataclass
class Model:
    nugget: np.ndarray
    sill: np.ndarray  # partial sill, both matrices in standardized property units
    range95: float
    mean: np.ndarray
    scale: np.ndarray


def fit(coords, values, cutoff, bins):
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('Khoảng cách lag tối đa phải dương.')
    scale = np.nanstd(values, axis=0, ddof=1)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Cần hai thuộc tính có phương sai dương.')
    table = empirical(coords, values, cutoff, bins)
    used = table.loc[table.pairs >= 3].copy()
    if min(used.groupby('curve').size().reindex(range(3), fill_value=0)) < 3:
        raise ValueError('Mỗi variogram cần ít nhất 3 lớp lag có từ 3 cặp. Hãy chỉnh khoảng cách hoặc số lớp lag.')
    ab = np.asarray(CURVES)[used.curve]
    a, b = ab.T
    obs = used.gamma.to_numpy() / (scale[a] * scale[b])
    h = used.distance.to_numpy()
    w = np.sqrt(used.pairs / used.groupby('curve').pairs.transform('sum')).to_numpy()

    def matrix(x, y, corr):
        cross = corr * np.sqrt(x*y)
        return np.array([[x, cross], [cross, y]])

    def residual(p):
        nugget, sill = matrix(*p[:3]), matrix(*p[3:6])
        return w * (nugget[a,b] + sill[a,b] * (-np.expm1(np.log(0.05)*h/p[6])) - obs)

    # Strict bounds on correlations also make local covariance solves well posed.
    result = least_squares(residual, [0.1,0.1,0,0.9,0.9,0,cutoff/2],
                           bounds=([1e-6,1e-6,-.999,1e-6,1e-6,-.999,cutoff*1e-4],
                                   [np.inf,np.inf,.999,np.inf,np.inf,.999,cutoff*4]),
                           x_scale='jac', max_nfev=1000)
    if not result.success:
        raise ValueError('Khớp LMC chưa hội tụ. Hãy điều chỉnh lớp lag.')
    p = result.x
    return Model(matrix(*p[:3]), matrix(*p[3:6]), p[6], np.nanmean(values, axis=0), scale), table


def predict(coords, values, targets, model, neighbors, ordinary_only=False):
    """One mean constraint per participating variable. Return estimates and variances."""
    obs = []
    for col in range(2):
        mask = np.isfinite(values[:, col])
        points = coords[mask]
        standardized = (values[mask, col] - model.mean[col]) / model.scale[col]
        _, idx = cKDTree(points).query(targets, k=list(range(1, min(neighbors, len(points))+1)))
        obs.append((points[idx], standardized[idx]))
    estimates = np.empty((len(targets), 2))
    variances = np.empty_like(estimates)
    for i, target in enumerate(targets):
        for channels in ([(0,), (1,)] if ordinary_only else [(0, 1)]):
            local = np.vstack([obs[c][0][i] for c in channels])
            data = np.concatenate([obs[c][1][i] for c in channels])
            types = np.concatenate([np.full(len(obs[c][1][i]), c) for c in channels])
            distances = cdist(local, local)
            def covariance(d, a, b):
                return (model.sill[a,b] * np.exp(np.log(0.05)*d/model.range95)
                        + model.nugget[a,b] * (d == 0))
            cov = covariance(distances, types[:,None], types)
            design = (types[:,None] == np.array(channels)).astype(float)
            system = np.block([[cov, design], [design.T, np.zeros((len(channels), len(channels)))]])
            c0 = covariance(cdist(local, target[None,:]), types[:,None], np.array(channels))
            rhs = np.vstack([c0, np.eye(len(channels))])
            solution = solve(system, rhs, assume_a='sym')
            cols = list(channels)
            estimates[i, cols] = (data @ solution[:len(data)]) * model.scale[cols] + model.mean[cols]
            v = np.diag(model.nugget + model.sill)[cols] - (rhs*solution).sum(axis=0)
            if (v < -1e-7 * np.diag(model.nugget + model.sill)[cols]).any():
                raise ValueError('Phương sai âm vượt sai số làm tròn. Kiểm tra điều kiện số của hệ.')
            variances[i, cols] = np.maximum(v, 0) * model.scale[cols]**2
    return estimates, variances


def grid(coords, values, model, vertical_scale, resolution, neighbors):
    counts = np.broadcast_to(resolution, (coords.shape[1],))
    if (counts < 2).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError('Mỗi trục cần ít nhất hai nút và số nút phải nguyên.')
    axes = [np.linspace(c.min(), c.max(), int(n)) for c,n in zip(coords.T,counts)]
    mesh = np.meshgrid(*axes, indexing='ij')
    targets = np.column_stack([x.ravel() for x in mesh])
    # Rescaling for the hull predicate improves conditioning without changing containment.
    origin, span = coords.min(axis=0), np.ptp(coords, axis=0)
    hull = Delaunay((coords-origin)/span)
    inside = hull.find_simplex((targets-origin)/span, tol=1e-10) >= 0
    est = np.full((len(targets),2), np.nan)
    var = np.full_like(est, np.nan)
    if not inside.any():
        raise ValueError('Chưa có nút lưới trong bao lồi. Hãy tăng độ phân giải.')
    est[inside], var[inside] = predict(_metric_coords(coords, vertical_scale), values,
                                      _metric_coords(targets[inside], vertical_scale),
                                      model, neighbors)
    return targets, est, var


def holdout(coords, values, groups, cutoff, bins, neighbors):
    """Refit on training data; both observations at every withheld location are hidden."""
    ids = np.arange(len(coords)) if groups is None else groups
    unique = np.unique(ids)
    if len(unique) < 3:
        raise ValueError('Cần ít nhất 3 giếng hoặc 3 nhóm vị trí cho kiểm định.')
    chosen = np.random.default_rng(42).choice(unique, size=max(1, round(len(unique)*.2)), replace=False)
    test = np.isin(ids, chosen)
    m, _ = fit(coords[~test], values[~test], cutoff, bins)
    rows = []
    for method, ordinary in [('Co-kriging', False), ('Ordinary kriging', True)]:
        pred, _ = predict(coords[~test], values[~test], coords[test], m, neighbors, ordinary)
        for col in range(2):
            error = pred[:,col] - values[test,col]
            error = error[np.isfinite(error)]
            if len(error):
                rows.append((method, col, len(error), error.mean(),
                             np.mean(abs(error)), np.sqrt(np.mean(error**2))))
    return pd.DataFrame(rows, columns=['method','property','n','ME','MAE','RMSE']), chosen
