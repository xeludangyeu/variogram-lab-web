# -*- coding: utf-8 -*-
"""Independent, reproducible variography and local kriging engine.

Geostatistical formulas follow established semivariogram conventions. This is NOT
GS+ software and will not reproduce undocumented GS+ optimization/lag policies
byte-for-byte. See README for comparison/calibration guidance.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import re
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, cdist
from scipy.stats import norm, rankdata

MODEL_NAMES = ('Linear', 'Spherical', 'Exponential', 'Gaussian', 'Matern 3/2', 'Matern 5/2', 'Pure Nugget')
DIRECTIONS = (0.0, 45.0, 90.0, 135.0)


@dataclass
class Dataset:
    frame: pd.DataFrame
    title: str
    source: str
    format: str


@dataclass
class Fit:
    model: str
    nugget: float
    sill: Optional[float]
    range_: Optional[float]
    slope: Optional[float]
    rss: float
    objective: float
    r2: float
    proportion: Optional[float]
    n_lags: int
    n_pairs: int
    success: bool
    warning: str = ''

    def dictionary(self) -> dict:
        d = asdict(self)
        d['range'] = d.pop('range_')
        return d


def _parse_geoeas(path: Path) -> Optional[Dataset]:
    """Parse GeoEAS/GSLIB files: line 1 title, line 2 number of variables,
    next N lines field names, then whitespace-separated numeric rows.
    """
    try:
        raw = path.read_text(encoding='utf-8-sig')
    except UnicodeDecodeError:
        raw = path.read_text(encoding='cp1252')
    lines = [line.rstrip('\r\n') for line in raw.splitlines()]
    if len(lines) < 4:
        return None
    try:
        ncols = int(lines[1].strip())
    except ValueError:
        return None
    if not (2 <= ncols <= 1000) or len(lines) < ncols + 3:
        return None
    headers = [line.strip() or f'Column {i+1}' for i, line in enumerate(lines[2:ncols+2])]
    values = []
    for lineno, line in enumerate(lines[ncols+2:], start=ncols+3):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = re.split(r'\s+', line)
        if len(parts) != ncols:
            raise ValueError(f'{path.name}: dòng {lineno} có {len(parts)} giá trị; yêu cầu {ncols}.')
        try:
            values.append([float(v) for v in parts])
        except ValueError as exc:
            raise ValueError(f'{path.name}: dữ liệu không phải số tại dòng {lineno}: {line}') from exc
    if not values:
        raise ValueError(f'{path.name}: không có bản ghi dữ liệu số.')
    # Preserve original field titles even if duplicates.
    unique = []
    for h in headers:
        name = h
        suffix = 2
        while name in unique:
            name = f'{h} ({suffix})'
            suffix += 1
        unique.append(name)
    return Dataset(pd.DataFrame(values, columns=unique), lines[0].strip(), str(path), 'GeoEAS/GSLIB')


def _parse_las(path: Path) -> Dataset:
    """LAS 2.0 single-file reader for unwrapped (~ASCII) numeric curves.

    This returns depth and logs as COLUMNS; it does NOT invent X/Y coordinates.
    For 3D, merge this table with surveyed wellpath coordinates (X,Y,Z/TVD).
    """
    try:
        text = path.read_text(encoding='utf-8-sig')
    except UnicodeDecodeError:
        text = path.read_text(encoding='cp1252')
    section = ''
    curves = []
    data = []
    null = -999.25
    wrap = 'NO'
    well = path.stem
    for ln, row in enumerate(text.splitlines(), 1):
        line = row.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('~'):
            section = line[1:].split()[0].lower()
            continue
        if section.startswith('well') or section.startswith('version'):
            key = line.split('.', 1)[0].strip().upper()
            val = line.split(':', 1)[0].split('.', 1)[-1].strip()
            if key == 'NULL':
                try: null = float(val)
                except ValueError: pass
            elif key == 'WELL' and val:
                well = val
            elif key == 'WRAP':
                wrap = val.upper()
        elif section.startswith('curve'):
            name = line.split('.', 1)[0].strip()
            unit = line.split('.', 1)[1].split(':', 1)[0].strip().split()[0] if '.' in line else ''
            if name:
                base = f'{name} ({unit})' if unit else name
                candidate = base; j = 2
                while candidate in curves:
                    candidate = f'{base} [{j}]'; j += 1
                curves.append(candidate)
        elif section.startswith('ascii') or section == 'a':
            try:
                values = [float(v) for v in line.split()]
            except ValueError as exc:
                raise ValueError(f'LAS: dòng {ln} có giá trị không phải số.') from exc
            data.append(values)
    if wrap != 'NO':
        raise ValueError('LAS WRAP=YES chưa hỗ trợ; xuất LAS unwrapped từ Petrel.')
    if not data or not curves:
        raise ValueError('LAS: thiếu bảng ~Curve hoặc ~Ascii.')
    if any(len(v) != len(curves) for v in data):
        raise ValueError('LAS: số cột ~Ascii khác ~Curve; kiểm tra định dạng.')
    df = pd.DataFrame(data, columns=curves).replace(null, np.nan)
    return Dataset(df, f'LAS well: {well}', str(path), 'LAS 2.0 (single well)')


def read_data(filename: str) -> Dataset:
    path = Path(filename).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    ext = path.suffix.lower()
    if ext == '.las':
        return _parse_las(path)
    if ext in ('.dat', '.txt', '.gslib', '.geoeas'):
        parsed = _parse_geoeas(path)
        if parsed:
            return parsed
    if ext in ('.xlsx', '.xlsm'):
        df = pd.read_excel(path, engine='openpyxl')
        fmt = 'Excel'
    elif ext in ('.csv', '.txt', '.dat', '.tsv'):
        df = pd.read_csv(path, sep='\t' if ext == '.tsv' else None, engine='python', encoding='utf-8-sig')
        fmt = 'CSV/TSV'
    else:
        raise ValueError('Định dạng chưa hỗ trợ. Dùng .DAT, .LAS, .CSV, .TSV, .TXT hoặc .XLSX.')
    if df.empty or df.shape[1] < 3:
        raise ValueError('Tệp phải có ít nhất ba cột (X, Y, thuộc tính) và có dữ liệu.')
    return Dataset(df, path.stem, str(path), fmt)


def transform_data(z: np.ndarray, mode: str) -> np.ndarray:
    """Return transformed copy; preserve the order of samples.

    Rank and normal score are computed by sample ranks; details may differ from
    GS+ transformed columns, which the GUI can load directly if exact matching
    of a provided transformed column is needed.
    """
    z = np.asarray(z, dtype=float)
    if mode == 'Gốc (không biến đổi)':
        return z.copy()
    if mode == 'log10':
        if np.any(z <= 0):
            raise ValueError('log10 yêu cầu tất cả giá trị Z > 0.')
        return np.log10(z)
    if mode == 'ln':
        if np.any(z <= 0):
            raise ValueError('ln yêu cầu tất cả giá trị Z > 0.')
        return np.log(z)
    if mode == 'sqrt':
        if np.any(z < 0):
            raise ValueError('sqrt yêu cầu tất cả giá trị Z >= 0.')
        return np.sqrt(z)
    if mode == 'Rank / (N+1)':
        return rankdata(z, method='average') / (len(z) + 1.0)
    if mode == 'Median indicator (Z >= median)':
        return (z >= np.median(z)).astype(float)
    if mode == 'Normal score (rankit)':
        return norm.ppf((rankdata(z, method='average') - 0.5) / len(z))
    raise ValueError(f'Không hỗ trợ biến đổi: {mode}')


def prepare_xyz(dataset: Dataset, xcol: str, ycol: str, zcol: str,
                transform: str = 'Gốc (không biến đổi)',
                missing_values: tuple[float, ...] = (-9999.0, -999.0, -999.25),
                coordinate_zcol: Optional[str] = None):
    """Return coordinates (N,2) or (N,3), property values, QC statistics.

    IMPORTANT: zcol is the PROPERTY, coordinate_zcol is the actual vertical
    coordinate (TVD/elevation/height). No fictitious vertical coordinates.
    """
    columns = [xcol, ycol] + ([coordinate_zcol] if coordinate_zcol else []) + [zcol]
    if len(set(columns)) != len(columns):
        raise ValueError('Tọa độ X, Y, Z và thuộc tính phải là các cột khác nhau.')
    for col in columns:
        if col not in dataset.frame.columns:
            raise KeyError(f'Không thấy cột: {col}')
    data = dataset.frame[columns].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    valid = np.all(np.isfinite(data),axis=1)
    for mv in missing_values:
        valid &= np.all(data != mv,axis=1)
    data = data[valid]
    ndim = 3 if coordinate_zcol else 2
    if len(data) < 6:
        raise ValueError('Cần ít nhất 6 dòng dữ liệu hợp lệ sau khi lọc giá trị thiếu.')
    frame = pd.DataFrame(data, columns=['x','y']+(['zcoord'] if ndim == 3 else [])+['property'])
    keys = ['x','y']+(['zcoord'] if ndim == 3 else [])
    duplicate_count = int(len(frame)-len(frame[keys].drop_duplicates()))
    if duplicate_count:
        frame = frame.groupby(keys,as_index=False,sort=False)['property'].mean()
    if len(frame) < 6:
        raise ValueError('Sau khi gộp tọa độ trùng còn dưới 6 điểm.')
    coords = frame[keys].to_numpy(dtype=float)
    values = transform_data(frame['property'].to_numpy(dtype=float),transform)
    if float(np.var(values)) < 1e-24:
        raise ValueError('Thuộc tính gần như không đổi nên không thể fit Variogram.')
    stats = {
        'dimension':ndim,
        'records':int(len(coords)),
        'excluded':int(len(dataset.frame) - int(valid.sum())),
        'duplicates_averaged':duplicate_count,
        'mean':float(values.mean()),
        'variance':float(np.var(values,ddof=1)),
        'minimum':float(values.min()),
        'maximum':float(values.max()),
        'median':float(np.median(values)),
        'x_span':float(np.ptp(coords[:,0])),
        'y_span':float(np.ptp(coords[:,1])),
    }
    if ndim == 3:
        stats['z_span'] = float(np.ptp(coords[:,2]))
        stats['geometry_rank'] = int(np.linalg.matrix_rank(coords-coords.mean(axis=0)))
        stats['geometry_warning'] = ('Các điểm không tạo thành phân bố thể tích 3D (tọa độ đồng phẳng/đồng tuyến). '
                                     'Có thể phân tích cặp điểm nhưng không thể coi là mô hình thể tích đáng tin cậy.') \
                                    if stats['geometry_rank'] < 3 else ''
    return coords,values,stats


def prepare_depth(dataset, depth_col, property_col, transform='Gốc (không biến đổi)', missing_values=(-9999.,-999.,-999.25)):
    if depth_col == property_col:
        raise ValueError('Depth và thuộc tính phải là hai cột khác nhau.')
    a=dataset.frame[[depth_col,property_col]].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    valid=np.isfinite(a).all(axis=1)
    for mv in missing_values: valid &= (a != mv).all(axis=1)
    frame=pd.DataFrame(a[valid],columns=['depth','property']).groupby('depth',as_index=False).mean()
    if len(frame)<6: raise ValueError('Cần ít nhất 6 độ sâu hợp lệ khác nhau.')
    c=frame[['depth']].to_numpy(); v=transform_data(frame.property.to_numpy(),transform)
    if np.var(v)<1e-24: raise ValueError('Thuộc tính gần như không đổi.')
    return c,v,dict(dimension=1,records=len(c),excluded=int((~valid).sum()),duplicates_averaged=int(valid.sum()-len(c)),mean=float(v.mean()),variance=float(np.var(v,ddof=1)),minimum=float(v.min()),maximum=float(v.max()),median=float(np.median(v)),depth_span=float(np.ptp(c)),geometry_warning='Chỉ phân tích theo độ sâu; không suy ra mặt bằng XY hoặc thể tích XYZ.')


def create_profile(coords,z,fit,*,nx=300,neighbors=12,method='Ordinary Kriging',power=2.,max_radius=None):
    if not 10<=nx<=300 or neighbors<3: raise ValueError('Grid NX 10–300; Neighbors >=3.')
    if method not in ('Ordinary Kriging','Simple Kriging','IDW') or power<=0: raise ValueError('Phương pháp hoặc IDW power không hợp lệ.')
    depth=np.linspace(coords[:,0].min(),coords[:,0].max(),nx)
    tree=cKDTree(coords)
    global_mean=float(np.mean(z))
    result=np.asarray([_kriging_at(np.array([d]),coords,z,tree,fit,neighbors,method,power,max_radius,global_mean) for d in depth])
    return depth,result[:,0],result[:,1]


def _scaled_coords(coords: np.ndarray, vertical_scale: float = 1.0) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] not in (1,2,3):
        raise ValueError('Tọa độ phải có dạng (N,1), (N,2) hoặc (N,3).')
    if not np.isfinite(vertical_scale) or vertical_scale <= 0:
        raise ValueError('Hệ số khoảng cách phương đứng phải > 0.')
    result=coords.copy()
    if coords.shape[1]==3:
        result[:,2] *= vertical_scale
    return result


def _metric_coords(coords: np.ndarray, vertical_scale: float = 1.0,
                   anisotropy_azimuth: Optional[float] = None,
                   anisotropy_ratio: float = 1.0) -> np.ndarray:
    """Transform coordinates into the effective distance metric.

    Azimuth is clockwise from North. ``anisotropy_ratio`` is minor/major
    continuity range (0 < ratio <= 1); the minor coordinate is scaled by 1/ratio.
    The input coordinates and all reported map axes remain in physical units.
    """
    result=_scaled_coords(coords,vertical_scale)
    if not np.isfinite(anisotropy_ratio) or not (0 < anisotropy_ratio <= 1):
        raise ValueError('Anisotropy ratio phải nằm trong (0, 1].')
    if anisotropy_azimuth is None:
        if anisotropy_ratio < 1.0:
            raise ValueError('Cần nhập major azimuth khi anisotropy ratio < 1.')
        return result
    if result.shape[1] < 2:
        raise ValueError('Geometric anisotropy yêu cầu tọa độ XY.')
    theta=np.radians(float(anisotropy_azimuth))
    x=result[:,0].copy(); y=result[:,1].copy()
    major=x*np.sin(theta)+y*np.cos(theta)
    minor=x*np.cos(theta)-y*np.sin(theta)
    result[:,0]=major
    result[:,1]=minor/anisotropy_ratio
    return result


def max_pair_distance(coords: np.ndarray) -> float:
    if len(coords) < 2:
        raise ValueError('Cần >=2 tọa độ.')
    return float(np.max(pdist(coords)))


def default_lags(coords: np.ndarray, vertical_scale: float = 1.0):
    active = 0.5 * max_pair_distance(_scaled_coords(coords,vertical_scale))
    return active, active / 15.0


def variogram(coords: np.ndarray, z: np.ndarray, active_lag: float,
              interval: float, *, azimuth: Optional[float] = None,
              angle_tolerance: float = 22.5, min_pairs: int = 1,
              estimator: str = 'Classical', vertical_scale: float = 1.0,
              direction: str = 'all', dip_tolerance: float = 22.5) -> pd.DataFrame:
    """2D/3D experimental variogram in the effective (possibly scaled) metric.

    3D: vertical_scale multiplies Z-coordinate DIFFERENCES. For horizontal
    directions, azimuth is clockwise from north + a horizontal-dip cone.
    For vertical direction, all azimuths are accepted near vertical axis.
    In 2D, the existing directional behavior is preserved.
    """
    coords = np.asarray(coords,dtype=float)
    z = np.asarray(z,dtype=float)
    if coords.ndim!=2 or coords.shape[1] not in (1,2,3) or len(coords)!=len(z):
        raise ValueError('coords cần (N,1)/(N,2)/(N,3) và z phải có cùng N.')
    if active_lag<=0 or interval<=0 or min_pairs<1:
        raise ValueError('Active Lag, Interval > 0 và min_pairs >= 1.')
    if not (0<angle_tolerance<=90) or not (0<dip_tolerance<=90):
        raise ValueError('Angle/Dip tolerance phải trong (0,90].')
    if direction not in ('all','horizontal','vertical'):
        raise ValueError('Direction phải là all/horizontal/vertical.')
    if estimator not in ('Classical', 'Cressie-Hawkins (robust)', 'Dowd (robust median)'):
        raise ValueError('Estimator chưa hỗ trợ: ' + str(estimator))
    scaled = _scaled_coords(coords,vertical_scale)
    n_bins=max(1,int(math.floor(active_lag / interval+1e-9)))
    if n_bins>2000:
        raise ValueError('Quá nhiều lớp lag (>2000).')
    cnt=np.zeros(n_bins,dtype=np.int64)
    dist_sum=np.zeros(n_bins);sqdiff_sum=np.zeros(n_bins)
    rootdiff_sum=np.zeros(n_bins)
    # Dowd uses the median absolute increment. A deterministic cap prevents
    # unbounded memory use for very large pair clouds; small datasets are exact.
    dowd_values=[[] for _ in range(n_bins)] if estimator=='Dowd (robust median)' else None
    dowd_sample_cap=200000
    for i in range(len(scaled)-1):
        delta=scaled[i+1:]-scaled[i]
        d=np.linalg.norm(delta,axis=1)
        ok=(d>0)&(d<min(active_lag,n_bins*interval))
        if coords.shape[1]==1:
            ok=(d>0)&(d<=active_lag+1e-10)&(d>=interval/2)&(d<(n_bins+.5)*interval)
        if coords.shape[1]==3:
            hor=np.hypot(delta[:,0],delta[:,1])
            dip=np.degrees(np.arctan2(np.abs(delta[:,2]),hor))
            if direction=='horizontal' or (azimuth is not None and direction!='vertical'):
                ok &= dip<=dip_tolerance
            if direction=='vertical':
                ok &= (90.-dip)<=dip_tolerance
        if coords.shape[1]>=2 and azimuth is not None and direction!='vertical':
            theta=np.degrees(np.arctan2(delta[:,0],delta[:,1]))%180.
            diff=np.abs((theta-azimuth+90.)%180.-90.)
            ok &= diff<=angle_tolerance
        if not np.any(ok):
            continue
        dist=d[ok]
        binid=np.minimum((dist/interval).astype(int),n_bins-1)
        if coords.shape[1]==1: binid=np.floor(dist/interval+.5).astype(int)-1
        difference=(z[i+1:]-z[i])[ok]
        cnt+=np.bincount(binid,minlength=n_bins)
        dist_sum+=np.bincount(binid,weights=dist,minlength=n_bins)
        sqdiff_sum+=np.bincount(binid,weights=difference*difference,minlength=n_bins)
        if estimator=='Cressie-Hawkins (robust)':
            rootdiff_sum+=np.bincount(binid,weights=np.sqrt(np.abs(difference)),minlength=n_bins)
        elif estimator=='Dowd (robust median)':
            absolute=np.abs(difference)
            for b in np.unique(binid):
                bucket=dowd_values[int(b)]
                room=dowd_sample_cap-len(bucket)
                if room>0:
                    values_b=absolute[binid==b]
                    if len(values_b)>room:
                        stride=max(1,int(np.ceil(len(values_b)/room)))
                        values_b=values_b[::stride][:room]
                    bucket.extend(values_b.tolist())
    n=cnt.astype(float)
    mean_h=np.divide(dist_sum,n,out=np.full(n_bins,np.nan),where=n>0)
    semivar=np.divide(0.5*sqdiff_sum,n,out=np.full(n_bins,np.nan),where=n>0)
    if estimator=='Cressie-Hawkins (robust)':
        root_mean=np.divide(rootdiff_sum,n,out=np.full(n_bins,np.nan),where=n>0)
        denominator=0.457+0.494/np.maximum(n,1)+0.045/np.maximum(n,1)**2
        semivar=0.5*root_mean**4/denominator
    elif estimator=='Dowd (robust median)':
        # For Gaussian increments, median(|ΔZ|)=0.67448975*sqrt(2γ).
        # This calibration makes the estimator comparable in scale to γ(h).
        calibration=2.0*(0.6744897501960817**2)
        semivar=np.asarray([
            (float(np.median(v))**2/calibration) if len(v) else np.nan
            for v in dowd_values
        ],dtype=float)
    df=pd.DataFrame({'lag_id':np.arange(1,n_bins+1),
                     'lag_from':np.arange(n_bins)*interval,
                     'lag_to':np.minimum(np.arange(1,n_bins+1)*interval,active_lag),
                     'lag_center':np.minimum((np.arange(n_bins)+0.5)*interval,active_lag),
                     'mean_distance':mean_h,'pairs':cnt,'semivariance':semivar})
    if coords.shape[1]==1:
        df['lag_center']=np.arange(1,n_bins+1)*interval
        df['lag_from']=df['lag_center']-interval/2
        df['lag_to']=np.minimum(df['lag_center']+interval/2,active_lag)
    df['used_for_fit']=(df['pairs']>=min_pairs)&np.isfinite(df['semivariance'])
    return df



def screen_unstable_lags(df: pd.DataFrame, *, enabled: bool = False,
                         relative_support: float = 0.30,
                         reference_fraction: float = 0.70) -> pd.DataFrame:
    """Optional objective screen for sparse, unstable experimental lag bins.

    Keeps ALL original semivariance/pair counts and explains each exclusion.
    The support threshold uses the median pair count from the first 70% of
    populated lag bins (typically better represented than the far tail).
    This does NOT remove bins merely because semivariance is high/low.
    No data points are deleted from the input dataset.
    """
    if not 0 <= relative_support <= 1:
        raise ValueError('Ngưỡng N(h) tương đối phải nằm trong 0..1.')
    result = df.copy(deep=True)
    eligible = result['used_for_fit'].to_numpy(dtype=bool)
    result['exclusion_reason'] = np.where(eligible,'', 'Ít cặp hơn Min pairs hoặc γ(h) không xác định')
    result['support_threshold'] = 0
    if not enabled:
        return result
    populated = result.loc[eligible,'pairs'].to_numpy(dtype=float)
    if len(populated) < 3:
        return result
    n_ref = max(3, int(np.ceil(len(populated)*reference_fraction)))
    baseline = float(np.median(populated[:n_ref]))
    cutoff = max(1, int(np.ceil(relative_support * baseline)))
    result['support_threshold'] = cutoff
    low = eligible & (result['pairs'].to_numpy(dtype=float) < cutoff)
    result.loc[low,'used_for_fit'] = False
    result.loc[low,'exclusion_reason'] = f'Ít cặp: N(h) < {cutoff} (ngưỡng hỗ trợ tự động)'
    return result


def estimate_empirical_sill(df: pd.DataFrame, *, tolerance: float = 0.16,
                            min_window: int = 3) -> dict:
    """Detect a stable far-lag *plateau*, not a forced sill.

    Tail windows of consecutive, sufficiently sampled lag bins are examined.
    Conditions: max relative deviation around weighted average and relative
    linear drift across window <= tolerance. Candidate must end in the
    latter half of accepted bins; the farthest valid window is used.
    If there is no such plateau, the empirical sill is UNDETERMINED.
    Fit-model sill and sample variance remain distinct quantities.
    """
    if not (0 < tolerance < 1) or min_window < 3:
        raise ValueError('Tolerance cần (0,1); min_window >= 3.')
    valid = df.loc[df['used_for_fit'] & np.isfinite(df['semivariance']) & (df['pairs']>0)].copy()
    valid = valid.sort_values('mean_distance')
    base = {'found':False, 'value':None,'lag_ids':[], 'h_from':None,'h_to':None,
            'tolerance':tolerance, 'message':'Chưa thấy vùng Semivariance ổn định đủ dài; không xác định Sill thực nghiệm.'}
    n = len(valid)
    if n < min_window:
        return base
    # Use only contiguous groups of original lag IDs; never jump across excluded bins.
    lag_id = valid['lag_id'].to_numpy(dtype=int)
    heights = valid['semivariance'].to_numpy(dtype=float)
    hs = valid['mean_distance'].to_numpy(dtype=float)
    pairs = valid['pairs'].to_numpy(dtype=float)
    # Protect against a spurious plateau at very short separations.
    start_threshold = max(0, int(np.floor(0.45*n)))
    candidates=[]
    for right in range(n-1, min_window-2, -1):
        if right < int(np.floor(0.66*n)):
            break
        for window in range(min(5,right+1), min_window-1, -1):
            left = right-window+1
            if left < start_threshold or np.any(np.diff(lag_id[left:right+1]) != 1):
                continue
            vals=heights[left:right+1]; x=hs[left:right+1]; w=pairs[left:right+1]
            mean=float(np.average(vals,weights=w))
            if mean <= 0 or not np.isfinite(mean):
                continue
            deviation=float(np.max(np.abs(vals-mean))/mean)
            if np.ptp(x)<=0:
                continue
            slope=float(abs(np.polyfit(x,vals,1)[0]) * np.ptp(x) / mean)
            if deviation <= tolerance and slope <= tolerance:
                candidates.append((right,window,left,mean,deviation,slope))
        # Prefer a stable farthest window when it exists, without selecting
        # the window that merely happens to make the sill numerically prettier.
        if candidates:
            break
    if not candidates:
        return base
    right,window,left,mean,deviation,slope=sorted(candidates,key=lambda v:(-v[0],-v[1]))[0]
    base.update(found=True,value=mean,lag_ids=lag_id[left:right+1].tolist(),
                h_from=float(hs[left]),h_to=float(hs[right]),
                deviation=deviation,slope=slope,
                message='Ứng viên plateau theo tiêu chí đã đặt, KHÔNG phải Sill được kiểm chứng độc lập.')
    return base


def variogram_surface(coords: np.ndarray, z: np.ndarray,
                      max_lag: float, bins_each_axis: int = 23,
                      min_pairs: int = 1, vertical_band: Optional[float] = None):
    """2D anisotropy semivariogram map (not an interpolated Z map)."""
    if bins_each_axis < 5 or bins_each_axis > 151:
        raise ValueError('Số ô mỗi chiều cần trong khoảng 5..151.')
    coords=np.asarray(coords,dtype=float)
    if coords.shape[1]==3 and vertical_band is None:
        raise ValueError('Bản đồ ΔX–ΔY của dữ liệu 3D phải đặt vertical_band (|ΔZ| tối đa).')
    edges = np.linspace(-max_lag, max_lag, bins_each_axis+1)
    totals = np.zeros((bins_each_axis, bins_each_axis))
    counts = np.zeros((bins_each_axis, bins_each_axis), dtype=int)
    for i in range(len(coords)-1):
        delta = coords[i+1:] - coords[i]
        diff = z[i+1:] - z[i]
        for sign in (1, -1):
            xx = sign*delta[:,0]
            yy = sign*delta[:,1]
            valid = (np.abs(xx) < max_lag) & (np.abs(yy) < max_lag)
            if coords.shape[1]==3:
                valid &= np.abs(delta[:,2])<=vertical_band
            ix = np.searchsorted(edges, xx[valid], side='right')-1
            iy = np.searchsorted(edges, yy[valid], side='right')-1
            key = iy*bins_each_axis + ix
            counts.flat[:] += np.bincount(key, minlength=bins_each_axis**2).astype(int)
            totals.flat[:] += np.bincount(key, weights=0.5*diff[valid]**2,
                                          minlength=bins_each_axis**2)
    values = np.full_like(totals, np.nan)
    np.divide(totals, counts, out=values, where=counts>=min_pairs)
    return values, counts, edges


def model_gamma(h, model: str, nugget: float, sill: Optional[float] = None,
                effective_range: Optional[float] = None,
                slope: Optional[float] = None):
    """Effective range follows GS+: spherical=A0, exponential=3*A0,
    Gaussian=sqrt(3)*A0, each approximate 95% of sill at range. Matérn 3/2
    and 5/2 use normalized effective ranges at the same 95% sill threshold.
    Linear has no finite sill/range; slope is gamma per unit separation.
    """
    h = np.asarray(h, dtype=float)
    u = np.maximum(h, 0.0)
    if model == 'Pure Nugget':
        y = np.full_like(u, nugget)
    elif model == 'Linear':
        if slope is None:
            raise ValueError('Linear cần slope.')
        y = nugget + max(0.,slope)*u
    else:
        if sill is None or effective_range is None or effective_range <= 0:
            raise ValueError('Spherical/Exponential/Gaussian cần sill và effective_range>0.')
        c = max(0.0, sill-nugget)
        v = u / effective_range
        if model == 'Spherical':
            part = np.where(v < 1, 1.5*v-0.5*v**3, 1.0)
        elif model == 'Exponential':
            part = -np.expm1(-3.0*v)
        elif model == 'Gaussian':
            part = -np.expm1(-3.0*v**2)
        elif model == 'Matern 3/2':
            q = 2.7388714566919155 * v
            correlation = (1.0 + np.sqrt(3.0)*q) * np.exp(-np.sqrt(3.0)*q)
            part = 1.0 - correlation
        elif model == 'Matern 5/2':
            q = 2.6469004546668544 * v
            root5q = np.sqrt(5.0)*q
            correlation = (1.0 + root5q + root5q**2/3.0) * np.exp(-root5q)
            part = 1.0 - correlation
        else:
            raise ValueError(f'Mô hình chưa hỗ trợ: {model}')
        y = nugget + c*part
    return np.where(u < 1e-12, 0.0, y)


def evaluate_fit(df: pd.DataFrame, model: str, nugget: float,
                 sill: Optional[float], effective_range: Optional[float],
                 slope: Optional[float], weight_mode: str = 'Không trọng số') -> Fit:
    valid = df[df['used_for_fit']].copy()
    if len(valid) < 3:
        raise ValueError('Cần >=3 lớp lag có đủ số cặp điểm để đánh giá mô hình.')
    h = valid['mean_distance'].to_numpy(float)
    actual = valid['semivariance'].to_numpy(float)
    prediction = model_gamma(h, model, nugget, sill, effective_range, slope)
    residual = actual-prediction
    rss = float(np.dot(residual, residual))
    weights = _weights(valid, weight_mode)
    objective = float(np.dot(weights, residual**2))
    ss_total = float(np.dot(actual-actual.mean(), actual-actual.mean()))
    r2 = 1-rss/ss_total if ss_total > 0 else (1.0 if rss < 1e-24 else float('nan'))
    proportion = None
    if model in ('Spherical','Exponential','Gaussian','Matern 3/2','Matern 5/2') and sill and sill > 0:
        proportion = max(0.0, (sill-nugget)/sill)
    if model == 'Pure Nugget':
        proportion = 0.0
    if model == 'Linear' and (slope or 0.) == 0:
        proportion = 0.0
    warning = ''
    if model in ('Spherical','Exponential','Gaussian','Matern 3/2','Matern 5/2') and effective_range is not None:
        width = float(np.median(df['lag_to'] - df['lag_from']))
        if effective_range < width:
            warning = 'Range nhỏ hơn bề rộng một lớp lag; khó xác định chính xác Range.'
        elif effective_range > float(df['lag_to'].max()):
            warning = 'Range lớn hơn Active Lag; chưa quan sát đầy đủ đoạn tiệm cận.'
    if r2 < 0.3:
        warning += ' Fit yếu (R² < 0.30).'
    return Fit(model, float(nugget), None if sill is None else float(sill),
               None if effective_range is None else float(effective_range),
               None if slope is None else float(slope), rss, objective, float(r2),
               proportion, len(valid), int(valid['pairs'].sum()), True,
               warning.strip())


def _weights(valid: pd.DataFrame, mode: str) -> np.ndarray:
    n = valid['pairs'].to_numpy(float)
    h = valid['mean_distance'].to_numpy(float)
    if mode == 'Không trọng số':
        w = np.ones_like(n)
    elif mode == 'Theo số cặp N(h)':
        w = n
    elif mode == 'Theo sqrt(N)':
        w = np.sqrt(n)
    elif mode == 'Ưu tiên khoảng cách ngắn':
        w = 1/np.maximum(h, np.min(h[h>0]))
    else:
        raise ValueError('Chế độ trọng số chưa hỗ trợ: '+mode)
    return w / max(np.mean(w), 1e-12)


def fit_one(df: pd.DataFrame, model: str,
            weight_mode: str = 'Không trọng số',
            max_nfev: int = 1200) -> Fit:
    valid = df[df['used_for_fit']]
    if len(valid) < 3:
        raise ValueError('Cần >=3 lớp lag có đủ số cặp điểm. Hãy giảm min_pairs hoặc tăng Active Lag.')
    h = valid['mean_distance'].to_numpy(float)
    target = valid['semivariance'].to_numpy(float)
    scale = max(float(np.nanmax(target)), float(np.nanmean(target)), 1e-12)
    y = target/scale
    weights = np.sqrt(_weights(valid, weight_mode))
    hmax = max(float(np.nanmax(h)), 1e-6)
    hmin = max(float(np.nanmin(h)), 1e-8)
    rng_min = hmin*0.005
    rng_max = hmax*50.0
    best = None
    best_ss = float('inf')

    if model == 'Pure Nugget':
        nugget = float(np.average(target, weights=weights**2))
        return evaluate_fit(df, model, nugget, None, None, None, weight_mode)

    def predict(params):
        if model == 'Linear':
            return model_gamma(h, model, max(0.,params[0])*scale,
                               slope=max(0.,params[1])*scale/hmax)/scale
        return model_gamma(h, model, max(0.,params[0])*scale,
                           (max(0.,params[0])+max(0.,params[1]))*scale,
                           max(rng_min,params[2]))/scale

    def residual(params):
        return weights * (predict(params)-y)

    if model == 'Linear':
        starts = [(float(max(0., np.min(y)*f)), float(max(0., (np.max(y)-np.min(y))*k)))
                  for f in (0.0,0.5,1.0) for k in (0.0,0.2,1.0,2.0)]
        bounds = ([0.,0.], [max(10.,5*np.max(y)), max(10.,10*np.max(y))])
    else:
        starts = []
        for f in (0.0, 0.25, 0.65, 1.0):
            for rfac in (0.15,0.4,0.8,1.4,3.0,7.0):
                starts.append((float(max(0., np.mean(y)*f)),
                               float(max(0., np.mean(y)*(1-f))),
                               float(np.clip(hmax*rfac, rng_min*1.1, rng_max*.99))))
        bounds = ([0.,0.,rng_min], [max(10., 5*np.max(y)),
                                      max(10.,10*np.max(y)),rng_max])

    for start in starts:
        try:
            res = least_squares(residual, np.asarray(start), bounds=bounds,
                                method='trf', max_nfev=max_nfev,
                                ftol=1e-11, xtol=1e-11, gtol=1e-11)
            cost = float(np.dot(res.fun, res.fun))
            if cost < best_ss:
                best_ss = cost
                best = res.x
        except (ValueError,FloatingPointError,OverflowError):
            pass
    if best is None:
        raise RuntimeError(f'Tối ưu {model} thất bại.')
    if model == 'Linear':
        n0, slope = float(best[0]*scale), float(best[1]*scale/hmax)
        result = evaluate_fit(df, model, n0, None, None, slope, weight_mode)
        if slope*hmax < 0.01*scale:
            result.warning = 'Độ dốc gần 0; mô hình gần Pure Nugget. ' + result.warning
        return result
    n0 = max(0., float(best[0]*scale))
    sill = n0 + max(0.,float(best[1]*scale))
    return evaluate_fit(df, model, n0, sill, float(best[2]), None, weight_mode)


def fit_all(df: pd.DataFrame, weight_mode: str = 'Không trọng số') -> list[Fit]:
    results = [fit_one(df, model, weight_mode) for model in MODEL_NAMES]
    # Sorting prioritizes weighted residual objective; deterministic tie-breaker
    # prefers simpler models to avoid spurious ranges for pure nugget data.
    return sorted(results, key=lambda r: (round(r.objective, 10),
                                          MODEL_NAMES.index(r.model)))


def fit_manual(df: pd.DataFrame, model: str, nugget: float,
               sill: Optional[float], effective_range: Optional[float],
               slope: Optional[float], weight_mode: str = 'Không trọng số') -> Fit:
    if not math.isfinite(nugget) or nugget < 0:
        raise ValueError('Nugget phải là số không âm.')
    if model in ('Spherical','Exponential','Gaussian','Matern 3/2','Matern 5/2'):
        if sill is None or sill < nugget:
            raise ValueError('Sill phải >= Nugget.')
        if effective_range is None or effective_range <= 0:
            raise ValueError('Range phải > 0.')
    if model == 'Linear' and (slope is None or slope < 0):
        raise ValueError('Linear cần slope không âm.')
    if model in ('Linear', 'Pure Nugget'):
        sill, effective_range = None, None
    if model == 'Pure Nugget':
        slope = None
    return evaluate_fit(df, model, nugget, sill, effective_range, slope, weight_mode)


def _kriging_at(xy: np.ndarray, coords: np.ndarray, z: np.ndarray,
                tree: cKDTree, fit: Fit, neighbors: int,
                method: str = 'Ordinary Kriging', power: float = 2.0,
                max_radius: Optional[float] = None,
                known_mean: Optional[float] = None) -> tuple[float,float]:
    """Estimate at one location using IDW, Ordinary Kriging or Simple Kriging.

    Simple Kriging uses the global known mean supplied by the calling workflow
    and the covariance implied by a bounded variogram model.
    """
    if method not in ('IDW','Ordinary Kriging','Simple Kriging'):
        raise ValueError('Phương pháp nội suy chưa hỗ trợ: '+str(method))
    if max_radius is not None and max_radius > 0:
        indices = tree.query_ball_point(xy, r=max_radius)
        if not indices:
            return np.nan, np.nan
        indices = np.asarray(indices, dtype=int)
        if len(indices)>neighbors:
            d = np.linalg.norm(coords[indices]-xy,axis=1)
            indices = indices[np.argsort(d)[:neighbors]]
    else:
        _, indices = tree.query(xy, k=min(neighbors,len(coords)))
        indices = np.atleast_1d(indices)
    selected = coords[indices]
    observed = z[indices]
    d = np.linalg.norm(selected-xy, axis=1)
    if np.min(d) < 1e-10:
        return float(observed[np.argmin(d)]), 0.0
    if method == 'IDW':
        weights = 1/np.maximum(d, 1e-12)**power
        weights /= weights.sum()
        return float(np.dot(weights,observed)), np.nan
    if method == 'Simple Kriging':
        if fit.model == 'Linear':
            raise ValueError('Simple Kriging yêu cầu mô hình variogram có sill hữu hạn; Linear không phù hợp.')
        total_sill = float(fit.sill) if fit.sill is not None else max(float(fit.nugget), 1e-12)
        mean = float(known_mean) if known_mean is not None else float(np.mean(observed))
        pair_dist = cdist(selected, selected)
        covariance = total_sill - model_gamma(
            pair_dist,fit.model,fit.nugget,fit.sill,fit.range_,fit.slope
        )
        covariance_to_target = total_sill - model_gamma(
            d,fit.model,fit.nugget,fit.sill,fit.range_,fit.slope
        )
        try:
            weights = np.linalg.solve(covariance,covariance_to_target)
        except np.linalg.LinAlgError:
            weights = np.linalg.lstsq(covariance,covariance_to_target,rcond=1e-10)[0]
        value = mean + float(np.dot(weights,observed-mean))
        variance = total_sill - float(np.dot(weights,covariance_to_target))
        return value, float(np.sqrt(max(variance,0.0)))
    if len(indices)<3:
        return np.nan, np.nan
    n = len(indices)
    pair_dist = cdist(selected, selected)
    G = model_gamma(pair_dist,fit.model,fit.nugget,fit.sill,fit.range_,fit.slope)
    system = np.empty((n+1,n+1))
    system[:n,:n] = G
    system[:n,n] = 1
    system[n,:n] = 1
    system[n,n] = 0
    rhs = np.append(model_gamma(d,fit.model,fit.nugget,fit.sill,fit.range_,fit.slope),1.)
    try:
        coeff = np.linalg.solve(system,rhs)
    except np.linalg.LinAlgError:
        coeff = np.linalg.lstsq(system,rhs,rcond=1e-10)[0]
    value = float(np.dot(coeff[:n],observed))
    variance = float(np.dot(coeff[:n],rhs[:n])+coeff[-1])
    return value, float(np.sqrt(max(variance,0.0)))


def create_map(coords: np.ndarray, z: np.ndarray, fit: Fit,
               *, nx: int = 55, ny: int = 55, margin: float = 0.05,
               neighbors: int = 12, method: str = 'Ordinary Kriging',
               power: float = 2.0, max_radius: Optional[float] = None,
               anisotropy_azimuth: Optional[float] = None,
               anisotropy_ratio: float = 1.0):
    if not (10 <= nx <= 300 and 10 <= ny <= 300):
        raise ValueError('nx, ny trong khoảng 10..300.')
    if neighbors < 3:
        raise ValueError('Số điểm lân cận phải >=3.')
    if method not in ('IDW','Ordinary Kriging','Simple Kriging'):
        raise ValueError('Phương pháp chưa hỗ trợ.')
    coords=np.asarray(coords,dtype=float); z=np.asarray(z,dtype=float)
    if coords.ndim!=2 or coords.shape[1]!=2 or len(coords)!=len(z):
        raise ValueError('Bản đồ 2D yêu cầu tọa độ XY và thuộc tính có cùng số mẫu.')
    xmin,xmax = float(np.min(coords[:,0])),float(np.max(coords[:,0]))
    ymin,ymax = float(np.min(coords[:,1])),float(np.max(coords[:,1]))
    wx = max(xmax-xmin,1e-9); wy = max(ymax-ymin,1e-9)
    xx,yy = np.meshgrid(np.linspace(xmin-margin*wx,xmax+margin*wx,nx),
                        np.linspace(ymin-margin*wy,ymax+margin*wy,ny))
    metric_coords=_metric_coords(coords,anisotropy_azimuth=anisotropy_azimuth,
                                 anisotropy_ratio=anisotropy_ratio)
    metric_queries=_metric_coords(np.column_stack((xx.ravel(),yy.ravel())),
                                  anisotropy_azimuth=anisotropy_azimuth,
                                  anisotropy_ratio=anisotropy_ratio)
    tree = cKDTree(metric_coords)
    global_mean=float(np.mean(z))
    res = [_kriging_at(q,metric_coords,z,tree,fit,neighbors,method,power,max_radius,global_mean)
           for q in metric_queries]
    estimate=np.array([v[0] for v in res]).reshape(xx.shape)
    sd=np.array([v[1] for v in res]).reshape(xx.shape)
    return xx,yy,estimate,sd

def leave_one_out(coords: np.ndarray, z: np.ndarray, fit: Fit,
                  neighbors: int = 12, method: str = 'Ordinary Kriging',
                  power: float = 2.0, vertical_scale: float = 1.0,
                  max_radius: Optional[float] = None,
                  anisotropy_azimuth: Optional[float] = None,
                  anisotropy_ratio: float = 1.0):
    if len(coords) < 6:
        raise ValueError('Cần >=6 mẫu để kiểm định chéo.')
    if method not in ('IDW','Ordinary Kriging','Simple Kriging'):
        raise ValueError('Phương pháp kiểm định chéo chưa hỗ trợ.')
    records = []
    metric_coords=_metric_coords(
        coords,vertical_scale,anisotropy_azimuth,anisotropy_ratio
    )
    for i in range(len(z)):
        mask = np.arange(len(z)) != i
        fold_mean=float(np.mean(z[mask]))
        est,sd = _kriging_at(
            metric_coords[i],metric_coords[mask],z[mask],
            cKDTree(metric_coords[mask]),fit,neighbors,method,power,
            max_radius,fold_mean
        )
        records.append((i+1,*[float(v) for v in coords[i]],float(z[i]),est,sd))
    column_names=(['id','depth'] if coords.shape[1]==1 else ['id','x','y'])+(['zcoord'] if coords.shape[1]==3 else [])+['observed','predicted','std_estimate']
    df=pd.DataFrame(records,columns=column_names)
    valid=df[np.isfinite(df['predicted'])]
    if len(valid)==0:
        raise ValueError('Không có điểm đủ lân cận để kiểm định chéo.')
    err=valid['predicted']-valid['observed']
    obs=valid['observed'].to_numpy()
    pred=valid['predicted'].to_numpy()
    mse=float(np.mean(err**2))
    metrics={
        'n':len(valid),
        'ME':float(err.mean()),
        'MAE':float(np.abs(err).mean()),
        'MSE':mse,
        'RMSE':float(np.sqrt(mse)),
        'R2_predict':float(1-np.sum((pred-obs)**2)/np.sum((obs-obs.mean())**2))
                     if np.sum((obs-obs.mean())**2)>0 else float('nan'),
        'Correlation':float(np.corrcoef(obs,pred)[0,1])
                      if len(valid)>1 and np.std(obs)>0 and np.std(pred)>0 else float('nan'),
    }
    if len(valid)>1:
        slope,intercept=np.polyfit(obs,pred,1)
        metrics['Regression_slope']=float(slope)
        metrics['Regression_intercept']=float(intercept)
    else:
        metrics['Regression_slope']=float('nan')
        metrics['Regression_intercept']=float('nan')
    sd=valid['std_estimate'].to_numpy(float)
    ok=np.isfinite(sd)&(sd>0)
    if ok.any():
        standardized=err.to_numpy(float)[ok]/sd[ok]
        metrics['Mean_standardized_error']=float(np.mean(standardized))
        metrics['RMS_standardized_error']=float(np.sqrt(np.mean(standardized**2)))
        metrics['Standardized_n']=int(ok.sum())
    else:
        metrics['Mean_standardized_error']=float('nan')
        metrics['RMS_standardized_error']=float('nan')
        metrics['Standardized_n']=0
    return df,metrics


def export_run(folder: str, dataset_title: str, var_name: str, stats: dict,
               lag_settings: dict, semivar: pd.DataFrame, directional: dict,
               fits: list[Fit], chosen: Fit, *, coords=None, z=None,
               grid=None, cv=None, cv_metrics=None):
    """Export numeric results, plots and settings with deterministic filenames."""
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    semivar.to_csv(folder/'isotropic_semivariance.csv',index=False,encoding='utf-8-sig')
    for az,table in directional.items():
        name=f'{int(az)}deg' if isinstance(az,(int,float)) else str(az).replace(' ','_')
        table.to_csv(folder/f'directional_{name}.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([f.dictionary() for f in fits]).to_csv(folder/'model_comparison.csv',index=False,encoding='utf-8-sig')
    if cv is not None:
        cv.to_csv(folder/'cross_validation.csv',index=False,encoding='utf-8-sig')
    data={'dataset':dataset_title,'variable':var_name,'statistics':stats,'lags':lag_settings,
          'models':[f.dictionary() for f in fits], 'selected':chosen.dictionary(),
          'cv_metrics':cv_metrics,
          'caveat':'Independent implementation; verify lag grouping and optimizer against GS+.'}
    with open(folder/'analysis.json','w',encoding='utf-8') as f:
        json.dump(_json_clean(data),f,ensure_ascii=False,indent=2,allow_nan=False,default=_json_float)
    if coords is not None and z is not None:
        cleaned={'depth':coords[:,0]} if coords.shape[1]==1 else {'x':coords[:,0],'y':coords[:,1]}
        if coords.shape[1]==3:
            cleaned['zcoord']=coords[:,2]
        cleaned[var_name]=z
        pd.DataFrame(cleaned).to_csv(folder/'clean_data.csv',index=False,encoding='utf-8-sig')
    if grid is not None:
        if len(grid)==3:
            depth,pred,sd=grid
            d={'Depth':depth}
            file_name='interpolation_profile_1D.csv'
        elif len(grid)==4:
            xx,yy,pred,sd=grid
            d={'X':xx.ravel(),'Y':yy.ravel()}
            file_name='interpolation_grid.csv'
        else:
            xx,yy,zz,pred,sd=grid
            d={'X':xx.ravel(),'Y':yy.ravel(),'Zcoord':zz.ravel()}
            file_name='interpolation_volume_3D.csv'
        d.update({'Property_estimate':pred.ravel(),'Estimation_SD':sd.ravel()})
        pd.DataFrame(d).to_csv(folder/file_name,index=False,encoding='utf-8-sig')
    return folder


def _json_clean(o):
    if isinstance(o,dict): return {k:_json_clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [_json_clean(v) for v in o]
    if isinstance(o,np.generic): return _json_clean(o.item())
    if isinstance(o,float) and not np.isfinite(o): return None
    return o


def _json_float(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f'Not serializable {type(o)}')


def plot_variograms(iso: pd.DataFrame, directions: dict, chosen: Fit,
                    var_name: str, variance: float, empirical_sill: Optional[dict] = None):
    """Show accepted/excluded lag points, model sill, sample variance and
    empirical plateau on the same plot with SEPARATE labels."""
    from matplotlib.figure import Figure
    fig=Figure(figsize=(12.4,7.1),dpi=110,layout='constrained')
    ditems=sorted(directions.items(),key=lambda kv: (str(kv[0])=='Vertical',str(kv[0])))
    n=len(ditems)
    ncols=2 if n<=4 else 3
    gs=fig.add_gridspec(2,ncols+1,width_ratios=[1.25]+[1]*ncols)
    ax=fig.add_subplot(gs[:,0]) if n else fig.add_subplot(111)
    accepted=iso[(iso['pairs']>0) & iso['used_for_fit']]
    excluded=iso[(iso['pairs']>0) & ~iso['used_for_fit']]
    ax.scatter(accepted.mean_distance,accepted.semivariance,marker='s',facecolors='white',
               edgecolors='black',s=42,label='Experimental / kept',zorder=4)
    if len(excluded):
        ax.scatter(excluded.mean_distance,excluded.semivariance,marker='x',
                   color='gray',s=42,label='Excluded from fit',zorder=3)
    if np.isfinite(variance):
        ax.axhline(variance,linestyle=':',color='0.45',label=f'Sample variance={variance:.4g}')
    hmax=float(iso['lag_to'].max())
    hx=np.linspace(1e-7,hmax,250)
    ax.plot(hx,model_gamma(hx,chosen.model,chosen.nugget,chosen.sill,chosen.range_,chosen.slope),
            linewidth=2,label=chosen.model)
    if chosen.sill is not None:
        ax.axhline(chosen.sill,linestyle='--',color='tab:orange',alpha=.9,
                   label=f'Fitted model sill={chosen.sill:.4g}')
    if empirical_sill and empirical_sill.get('found'):
        ax.axhline(empirical_sill['value'],linestyle='-.',color='tab:green',linewidth=1.6,
                   label=f'Plateau candidate={empirical_sill["value"]:.4g}')
        for lagid in empirical_sill['lag_ids']:
            sub=iso.loc[iso['lag_id']==lagid]
            if len(sub):
                ax.scatter(sub.mean_distance,sub.semivariance,facecolors='none',
                           edgecolors='tab:green',s=100,linewidth=1.4,zorder=5)
    ax.set(title=f'{"Isotropic" if n else "Depth variogram (1D)"} | {var_name}',xlabel='Effective separation distance h',ylabel='Semivariance γ(h)')
    ax.grid(alpha=.22);ax.legend(fontsize=8,loc='best')
    if empirical_sill and not empirical_sill.get('found'):
        ax.text(.02,.02,'Empirical sill: not identifiable',transform=ax.transAxes,
                fontsize=8,color='firebrick',ha='left',va='bottom')
    for idx,(name,tab) in enumerate(ditems):
        axd=fig.add_subplot(gs[idx//ncols,1+idx%ncols])
        s=tab[tab['pairs']>0]
        axd.scatter(s.mean_distance,s.semivariance,marker='s',facecolors='white',edgecolors='black',s=25)
        label=f'{name:.0f}° (north azimuth)' if isinstance(name,(float,int)) else str(name)
        axd.set(title=label,xlabel='Distance h',ylabel='γ(h)')
        axd.grid(alpha=.2)
    return fig


def plot_map(coords: np.ndarray, z: np.ndarray, grid, label: str):
    from matplotlib.figure import Figure
    xx,yy,pred,sd=grid
    fig=Figure(figsize=(11.3,5.6),dpi=110,layout='constrained')
    ax1=fig.add_subplot(121)
    artist=ax1.contourf(xx,yy,pred,levels=15,cmap='viridis')
    ax1.scatter(coords[:,0],coords[:,1],s=14,facecolors='white',edgecolors='black',linewidths=.4)
    fig.colorbar(artist,ax=ax1,label=label)
    ax1.set(title='2D - estimate',xlabel='X coordinate',ylabel='Y coordinate',aspect='equal')
    ax2=fig.add_subplot(122)
    if np.any(np.isfinite(sd)):
        im=ax2.contourf(xx,yy,sd,levels=15,cmap='magma')
        fig.colorbar(im,ax=ax2,label='Estimation SD')
    else:
        ax2.text(.5,.5,'IDW does not provide kriging SD',ha='center',va='center',transform=ax2.transAxes)
    ax2.scatter(coords[:,0],coords[:,1],s=12,facecolors='white',edgecolors='black',linewidths=.4)
    ax2.set(title='Uncertainty / method note',xlabel='X coordinate',ylabel='Y coordinate',aspect='equal')
    return fig


def plot_3d(grid, label: str):
    from matplotlib.figure import Figure
    xx,yy,pred,_=grid
    fig=Figure(figsize=(9.4,6.5),dpi=110,layout='constrained')
    ax=fig.add_subplot(111,projection='3d')
    surf=ax.plot_surface(xx,yy,pred,cmap='viridis',linewidth=0,antialiased=True)
    ax.set(xlabel='X coordinate',ylabel='Y coordinate',zlabel=label,title=f'3D surface: {label}')
    fig.colorbar(surf,ax=ax,shrink=.7,pad=.12)
    return fig


def create_volume(coords: np.ndarray, z: np.ndarray, fit: Fit,
                  *, nx: int = 24, ny: int = 24, nz: int = 8,
                  margin: float = 0.0, neighbors: int = 12,
                  method: str = 'Ordinary Kriging', power: float = 2.,
                  max_radius: Optional[float] = None,
                  vertical_scale: float = 1.0,
                  anisotropy_azimuth: Optional[float] = None,
                  anisotropy_ratio: float = 1.0):
    """Genuine XYZ volume interpolation on 3D grid, without fabricating Zcoord."""
    coords=np.asarray(coords,dtype=float)
    if coords.ndim!=2 or coords.shape[1]!=3:
        raise ValueError('Nội suy 3D yêu cầu ba cột tọa độ X,Y,Z thật.')
    if np.linalg.matrix_rank(coords-coords.mean(axis=0))<3:
        raise ValueError('Dữ liệu không tạo thành khối 3D: cần nhiều điểm không đồng phẳng.')
    if not (4<=nx<=100 and 4<=ny<=100 and 3<=nz<=80):
        raise ValueError('Grid 3D: NX/NY 4..100, NZ 3..80.')
    if nx*ny*nz>25000:
        raise ValueError('Tổng số ô lưới 3D vượt 25.000; giảm NX,NY,NZ để tránh treo giao diện.')
    if neighbors<3:
        raise ValueError('Cần >=3 điểm lân cận.')
    if method not in ('Ordinary Kriging','Simple Kriging','IDW'):
        raise ValueError('Phương pháp chưa hỗ trợ.')
    axes=[]
    for axis, num in enumerate((nx,ny,nz)):
        mi=float(np.min(coords[:,axis]));ma=float(np.max(coords[:,axis]))
        ext=(ma-mi)*margin
        axes.append(np.linspace(mi-ext,ma+ext,num))
    xx,yy,zz=np.meshgrid(*axes,indexing='ij')
    physical=np.column_stack([xx.ravel(),yy.ravel(),zz.ravel()])
    scaled_coords=_metric_coords(coords,vertical_scale,anisotropy_azimuth,anisotropy_ratio)
    scaled_queries=_metric_coords(physical,vertical_scale,anisotropy_azimuth,anisotropy_ratio)
    tree=cKDTree(scaled_coords)
    global_mean=float(np.mean(z))
    results=[_kriging_at(q,scaled_coords,z,tree,fit,neighbors,method,power,max_radius,global_mean)
             for q in scaled_queries]
    estimation=np.array([t[0] for t in results],dtype=float).reshape(xx.shape)
    uncertainty=np.array([t[1] for t in results],dtype=float).reshape(xx.shape)
    return xx,yy,zz,estimation,uncertainty


def plot_volume_slices(volume, label: str, depth_index: Optional[int] = None):
    """Orthogonal XY, XZ, YZ slices from a genuine XYZ volume, not relief."""
    from matplotlib.figure import Figure
    xx,yy,zz,pred,sd=volume
    ii,jj,kk=(np.array(pred.shape)//2).astype(int)
    if depth_index is not None:
        kk=int(np.clip(depth_index,0,pred.shape[2]-1))
    fig=Figure(figsize=(12.6,7.5),dpi=110,layout='constrained')
    gs=fig.add_gridspec(2,3,width_ratios=[1,1,0.045],wspace=0.10,hspace=0.14)
    axy=fig.add_subplot(gs[0,0]);axz=fig.add_subplot(gs[0,1])
    ayz=fig.add_subplot(gs[1,0]);asd=fig.add_subplot(gs[1,1])
    finite=pred[np.isfinite(pred)]
    if len(finite)==0:
        raise ValueError('Không có giá trị ước lượng hợp lệ.')
    lo,hi=np.nanpercentile(finite,[2,98])
    if lo==hi: hi=lo+1
    plots=[
        (axy,xx[:,:,kk],yy[:,:,kk],pred[:,:,kk],f'XY @ Z={zz[0,0,kk]:.4g}','X','Y'),
        (axz,xx[:,jj,:],zz[:,jj,:],pred[:,jj,:],f'XZ @ Y={yy[0,jj,0]:.4g}','X','Z coordinate'),
        (ayz,yy[ii,:,:],zz[ii,:,:],pred[ii,:,:],f'YZ @ X={xx[ii,0,0]:.4g}','Y','Z coordinate'),
    ]
    colored=None
    for ax,xval,yval,v,title,xlab,ylab in plots:
        colored=ax.pcolormesh(xval,yval,np.ma.masked_invalid(v),cmap='viridis',
                              shading='auto',vmin=lo,vmax=hi)
        ax.set(title=title,xlabel=xlab,ylabel=ylab)
    cax1=fig.add_subplot(gs[0,2])
    fig.colorbar(colored,cax=cax1,label=label)
    finite_sd=sd[np.isfinite(sd)]
    if len(finite_sd):
        err=asd.pcolormesh(xx[:,:,kk],yy[:,:,kk],sd[:,:,kk],shading='auto',cmap='magma')
        cax2=fig.add_subplot(gs[1,2])
        fig.colorbar(err,cax=cax2,label='Estimation SD')
        asd.set(title=f'Uncertainty XY @ Z={zz[0,0,kk]:.4g}',xlabel='X',ylabel='Y')
    else:
        asd.axis('off')
        asd.text(.5,.5,'IDW: no Kriging uncertainty',ha='center',va='center',transform=asd.transAxes)
    fig.suptitle('3D INTERPOLATION - ORTHOGONAL SLICES',fontweight='bold')
    return fig


def plot_volume_3d(volume, coords: np.ndarray, values: np.ndarray, label: str,
                   max_points: int = 3500):
    """3D physical XYZ colored point cloud of voxel centers (not fake surface)."""
    from matplotlib.figure import Figure
    xx,yy,zz,pred,_=volume
    xyz=np.column_stack([xx.ravel(),yy.ravel(),zz.ravel()])
    vals=pred.ravel()
    finite=np.isfinite(vals)
    xyz=xyz[finite];vals=vals[finite]
    if len(vals)>max_points:
        idx=np.linspace(0,len(vals)-1,max_points).astype(int)
        xyz=xyz[idx];vals=vals[idx]
    fig=Figure(figsize=(10.2,7.0),dpi=110,layout='constrained')
    ax=fig.add_subplot(111,projection='3d')
    img=ax.scatter(xyz[:,0],xyz[:,1],xyz[:,2],c=vals,cmap='viridis',s=9,alpha=.23,linewidths=0)
    ax.scatter(coords[:,0],coords[:,1],coords[:,2],s=10,c='black',alpha=.65,label='Observed samples')
    ax.set(xlabel='X coord',ylabel='Y coord',zlabel='Z coord',title=f'XYZ volume estimates: {label}')
    # Geology depth positive-down display convention is a GUI option; do not assume it here.
    fig.colorbar(img,ax=ax,label=label,shrink=.7)
    ax.legend(loc='upper left',fontsize=8)
    return fig
