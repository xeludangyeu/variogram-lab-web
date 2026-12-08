# -*- coding: utf-8 -*-
"""VARIOGRAM LAB WEB - Streamlit front-end for the V5 VIP geostatistics engine."""
from __future__ import annotations

import hashlib
import io, json, math, tempfile, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy.spatial import cKDTree
from scipy.interpolate import griddata, RBFInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates

from variogram_core import (
    DIRECTIONS, MODEL_NAMES, Dataset, Fit, create_map, create_profile, create_volume,
    default_lags, estimate_empirical_sill, fit_all, fit_manual, leave_one_out,
    model_gamma, plot_variograms, prepare_depth, prepare_xyz, read_data, screen_unstable_lags,
    variogram, variogram_surface, _metric_coords,
)
from advanced_v5 import balanced_neighbor_search, data_quality_summary, directional_range_summary
from reporting_v5 import build_excel_workbook, build_html_report, figure_bytes
import visual_v4 as visual
from cokriging_ui import render as render_cokriging
from grid_settings import grid_controls
from grid_diagnostics import sensitivity_panel, well_groups
from distribution_qc import RAW, METHODS, ADAPTIVE, transform_property, qc_panel, updated_stats

# -----------------------------------------------------------------------------
# Page configuration and visual system
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Variogram Lab | Spatial Geostatistics", page_icon="📐", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#172b4d; --muted:#65758b; --line:#e5eaf1; --blue:#2457d6; --teal:#0e9f9a; --panel:#ffffff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(180deg,#f5f8fc 0%,#f7f9fc 45%,#f3f6fb 100%); color:var(--ink); }
.block-container { max-width:1720px; padding-top:1.25rem; padding-bottom:2.6rem; }
[data-testid="stSidebar"] { background:#101d34; }
[data-testid="stSidebar"] * { color:#e8eef9 !important; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background:#1a2b48; border:1px dashed #607493; }
.hero { padding:25px 30px; border:1px solid rgba(255,255,255,.12); border-radius:20px; background:radial-gradient(circle at 88% 12%,rgba(78,205,196,.22),transparent 28%),linear-gradient(115deg,#0d1b31 0%,#173a69 58%,#126d7d 100%); color:white; box-shadow:0 14px 34px rgba(18,42,76,.18); margin-bottom:20px; }
.hero-kicker { color:#b8d7f2; font-size:12px; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
.hero-title { font-family:'Manrope',sans-serif; font-size:29px; font-weight:800; line-height:1.18; margin:5px 0 7px; }
.hero-sub { color:#d7e5f4; font-size:14px; }
.metric-card { background:linear-gradient(180deg,#ffffff 0%,#fbfdff 100%); border:1px solid var(--line); border-radius:15px; padding:15px 17px; box-shadow:0 4px 15px rgba(24,48,82,.055); min-height:92px; }
.metric-label { color:#708098; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.08em; }
.metric-value { color:#172b4d; font-family:'Manrope',sans-serif; font-size:23px; font-weight:800; margin-top:3px; }
.metric-note { color:#8a97a9; font-size:11px; }
.section-head { font-family:'Manrope',sans-serif; color:#172b4d; font-size:20px; font-weight:800; margin:10px 0 3px; letter-spacing:-.02em; }
.section-sub { color:#718096; font-size:12px; margin-bottom:10px; }
div[data-testid="stTabs"] button { font-weight:700; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:#2457d6; border-bottom-color:#2457d6; }
.stButton>button, .stDownloadButton>button { border-radius:9px; font-weight:700; border:1px solid #cdd8e7; min-height:2.45rem; }
.stButton>button[kind="primary"] { background:linear-gradient(110deg,#2457d6,#167e9b); border:0; }
[data-testid="stDataFrame"] { border:1px solid #e5eaf1; border-radius:12px; overflow:hidden; box-shadow:0 3px 12px rgba(24,48,82,.035); }\n.stPlotlyChart { background:#fff; border:1px solid #e8edf4; border-radius:14px; padding:6px 8px 2px; box-shadow:0 4px 16px rgba(24,48,82,.04); }\n[data-testid="stSidebar"] { background:linear-gradient(180deg,#0d1b31 0%,#142b4b 100%); border-right:1px solid rgba(255,255,255,.08); }\n[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#dce6f3; }\n[data-testid="stSidebar"] hr { border-color:rgba(220,230,243,.18); }
div[data-testid="stExpander"] { background:white; border:1px solid var(--line); border-radius:12px; }
[data-testid="stMetric"] { background:white; border:1px solid var(--line); border-radius:12px; padding:12px 14px; }
[data-testid="stAlert"] { border-radius:10px; }
.small-note { color:#7b8798; font-size:11px; }
</style>
<div class="hero">
  <div class="hero-kicker">HYBRID INTERFACE · SPATIAL GEOSTATISTICS PLATFORM</div>
  <div class="hero-title">VARIOGRAM LAB <span style="color:#79d7d2">WEB</span></div>
  <div class="hero-sub">Experimental variography · AutoFit · Anisotropy · Kriging · 1D / 2D / XYZ 3D</div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
TRANSFORMS = METHODS
WEIGHTS = ['Không trọng số', 'Theo số cặp N(h)', 'Theo sqrt(N)', 'Ưu tiên khoảng cách ngắn']
ESTIMATORS = ['Classical', 'Cressie-Hawkins (robust)', 'Dowd (robust median)']
PALETTE = {'Scientific':'Viridis', 'GS+ Spectrum':'Turbo', 'Terrain':'Earth', 'Cividis':'Cividis', 'Thermal':'Magma'}
PLOT_LAYOUT = dict(
    template='plotly_white', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#ffffff',
    font=dict(family='DM Sans, sans-serif', color='#233550', size=12),
    margin=dict(l=48,r=28,t=66,b=48), hoverlabel=dict(bgcolor='#10213d',font_color='white'),
)

def guess_col(cols, words, fallback=0):
    for c in cols:
        name=str(c).strip().lower()
        for w in words:
            if w in ('x','y','z'):
                if name == w or name.startswith(w+'_') or name.startswith(w+' ') or name.startswith(w+'('): return c
            elif w in name:
                return c
    return cols[min(fallback, len(cols)-1)]

def fmt(x, digits=5):
    try:
        if x is None or not np.isfinite(float(x)): return '—'
        return f'{float(x):,.{digits}g}'
    except Exception: return '—'

def metric_card(label, value, note=''):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def style_fig(fig, height=440):
    fig.update_layout(**PLOT_LAYOUT, height=height, autosize=True)
    fig.update_xaxes(showgrid=True, gridcolor='#edf1f6', zeroline=False, linecolor='#d8e0eb')
    fig.update_yaxes(showgrid=True, gridcolor='#edf1f6', zeroline=False, linecolor='#d8e0eb')
    return fig

def build_anisotropy_display(surf, counts, edges, min_support, resolution=300):
    """Build a smooth, display-only anisotropy surface with a support-aware mask.

    The empirical semivariance and integer pair-count arrays are never modified.
    A regularized thin-plate RBF reduces cell-to-cell noise; a soft support mask
    and nearest-observation distance prevent visually attractive extrapolation
    into areas that are not adequately sampled.
    """
    centers = (edges[:-1] + edges[1:]) / 2.0
    bx, by = np.meshgrid(centers, centers)
    valid = np.isfinite(surf) & (counts >= min_support)
    if int(valid.sum()) < 4:
        raise ValueError("Không đủ ô lag có hỗ trợ (N pairs) để dựng bề mặt mượt.")

    points = np.column_stack((bx[valid], by[valid]))
    values = np.asarray(surf[valid], dtype=float)
    cell_width = float(np.median(np.diff(edges)))
    if not np.isfinite(cell_width) or cell_width <= 0:
        raise ValueError("Khoảng cách giữa các lớp lag không hợp lệ.")

    fine_axis = np.linspace(float(centers[0]), float(centers[-1]), int(resolution))
    fx, fy = np.meshgrid(fine_axis, fine_axis)
    query = np.column_stack((fx.ravel() / cell_width, fy.ravel() / cell_width))
    points_scaled = points / cell_width

    # Normalize gamma before fitting so the regularization behaves consistently
    # for porosity, permeability and other variables with very different units.
    value_center = float(np.median(values))
    value_scale = float(np.nanpercentile(values, 90) - np.nanpercentile(values, 10))
    if not np.isfinite(value_scale) or value_scale <= np.finfo(float).eps:
        value_scale = float(np.nanstd(values))
    if not np.isfinite(value_scale) or value_scale <= np.finfo(float).eps:
        value_scale = 1.0
    values_scaled = (values - value_center) / value_scale

    # Thin-plate RBF gives a continuous surface. Use local neighborhoods only
    # for dense lag grids to keep browser refreshes responsive.
    try:
        neighbors = None if len(points) <= 420 else min(64, len(points))
        interpolator = RBFInterpolator(
            points_scaled, values_scaled,
            kernel="thin_plate_spline", smoothing=0.045, neighbors=neighbors
        )
        predicted = np.empty(len(query), dtype=float)
        chunk_size = 12000
        for begin in range(0, len(query), chunk_size):
            finish = min(begin + chunk_size, len(query))
            predicted[begin:finish] = interpolator(query[begin:finish])
        smooth = predicted.reshape(fx.shape) * value_scale + value_center
    except Exception:
        # Robust fallback for sparse or nearly collinear support configurations.
        try:
            smooth = griddata(points, values, (fx, fy), method="cubic")
        except Exception:
            smooth = griddata(points, values, (fx, fy), method="linear")
        if smooth is None or not np.isfinite(smooth).any():
            smooth = griddata(points, values, (fx, fy), method="nearest")

    # Gentle final Gaussian finishing removes tiny numerical ripples. It is
    # applied only to the display surface and is not used by any estimator.
    finite = np.isfinite(smooth)
    numerator = gaussian_filter(np.where(finite, smooth, 0.0), sigma=1.45)
    denominator = gaussian_filter(finite.astype(float), sigma=1.45)
    smooth = np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan),
        where=denominator > 0.18
    )
    smooth = np.maximum(smooth, 0.0)

    # Smooth occupancy rather than using a hard rectangular cell mask. The
    # nearest-support limit keeps the rounded boundary local to real lag cells.
    index_axis = np.linspace(0, len(centers) - 1, int(resolution))
    row_index, col_index = np.meshgrid(index_axis, index_axis, indexing="ij")
    occupancy = gaussian_filter(valid.astype(float), sigma=1.05)
    occupancy_hi = map_coordinates(
        occupancy, [row_index, col_index], order=3, mode="nearest"
    )
    occupancy_hi = np.clip(occupancy_hi, 0.0, 1.0)
    nearest, _ = cKDTree(points_scaled).query(query, k=1)
    nearest = nearest.reshape(fx.shape)
    supported = (occupancy_hi >= 0.055) & (nearest <= 2.45)
    smooth[~supported] = np.nan

    # This second layer is a smoothed visualization of pair support only.
    # The exact integer N-pairs matrix is retained for the table and exports.
    support_blur = gaussian_filter(np.asarray(counts, dtype=float), sigma=1.05)
    support_hi = map_coordinates(
        support_blur, [row_index, col_index], order=3, mode="nearest"
    )
    support_hi = np.clip(support_hi, 0.0, None)
    return fine_axis, fine_axis, smooth, fine_axis, fine_axis, support_hi, valid, centers

def make_variogram_fig(iso, chosen, variance, empirical, var_name, palette='Scientific'):
    fig = go.Figure()
    kept = iso[(iso['pairs']>0) & iso['used_for_fit'] & np.isfinite(iso['mean_distance']) & np.isfinite(iso['semivariance'])]
    excluded = iso[(iso['pairs']>0) & ~iso['used_for_fit'] & np.isfinite(iso['mean_distance']) & np.isfinite(iso['semivariance'])]
    if len(kept):
        fig.add_trace(go.Scatter(x=kept.mean_distance,y=kept.semivariance,mode='markers',name='Experimental · included',
            marker=dict(size=10,color='#0e9f9a',line=dict(color='white',width=1.5),symbol='circle'),
            customdata=kept[['pairs','lag_id']].to_numpy(),
            hovertemplate='h = %{x:.4g}<br>γ(h) = %{y:.5g}<br>Pairs = %{customdata[0]}<br>Lag = %{customdata[1]}<extra></extra>'))
    if len(excluded):
        fig.add_trace(go.Scatter(x=excluded.mean_distance,y=excluded.semivariance,mode='markers',name='Excluded from fit',
            marker=dict(size=10,color='#e16a68',symbol='x',line=dict(width=2)),
            customdata=excluded[['pairs','lag_id']].to_numpy(),
            hovertemplate='h = %{x:.4g}<br>γ(h) = %{y:.5g}<br>Pairs = %{customdata[0]}<br>Lag = %{customdata[1]}<extra></extra>'))
    xmax = float(iso['lag_to'].max()) if len(iso) else 1.0
    hx = np.linspace(max(xmax/500,1e-8),xmax,500)
    gy = model_gamma(hx,chosen.model,chosen.nugget,chosen.sill,chosen.range_,chosen.slope)
    fig.add_trace(go.Scatter(x=hx,y=gy,mode='lines',name=f'{chosen.model} · fitted',line=dict(color='#2457d6',width=3.2),hovertemplate='h = %{x:.4g}<br>Model γ(h) = %{y:.5g}<extra></extra>'))
    fig.add_hline(y=variance,line_dash='dot',line_color='#8b96a7',line_width=1.6,annotation_text=f'Sample variance {fmt(variance,4)}',annotation_position='top left')
    if chosen.sill is not None:
        fig.add_hline(y=chosen.sill,line_dash='dash',line_color='#e3a12f',line_width=1.8,annotation_text=f'Model sill {fmt(chosen.sill,4)}',annotation_position='top right')
    if empirical and empirical.get('found'):
        fig.add_hline(y=empirical['value'],line_dash='dashdot',line_color='#15966d',line_width=1.7,annotation_text=f'Plateau candidate {fmt(empirical["value"],4)}',annotation_position='bottom right')
        sub=iso[iso.lag_id.isin(empirical['lag_ids'])]
        if len(sub): fig.add_trace(go.Scatter(x=sub.mean_distance,y=sub.semivariance,mode='markers',name='Plateau window',marker=dict(size=15,color='rgba(0,0,0,0)',line=dict(color='#15966d',width=2.2)),hoverinfo='skip'))
    fig.update_layout(title=dict(text=f'ISOTROPIC EXPERIMENTAL VARIOGRAM · {var_name}',x=.02,xanchor='left'),
        xaxis_title='Separation distance, h',yaxis_title='Semivariance, γ(h)',legend=dict(orientation='h',y=1.12,x=0.01),
        hovermode='closest')
    return style_fig(fig,480)

def make_direction_fig(tab, label, chosen, var_name):
    fig=go.Figure()
    s=tab[(tab.pairs>0)&np.isfinite(tab.mean_distance)&np.isfinite(tab.semivariance)]
    if len(s):
        fig.add_trace(go.Scatter(x=s.mean_distance,y=s.semivariance,mode='markers',name='Directional pairs',
            marker=dict(size=8,color='#159f9a',line=dict(color='white',width=1)),customdata=s[['pairs','lag_id']],
            hovertemplate='h = %{x:.4g}<br>γ(h) = %{y:.5g}<br>N(h) = %{customdata[0]}<extra></extra>'))
    xmax=float(tab.lag_to.max()) if len(tab) else 1
    if xmax>0:
        hx=np.linspace(max(xmax/300,1e-8),xmax,300)
        fig.add_trace(go.Scatter(x=hx,y=model_gamma(hx,chosen.model,chosen.nugget,chosen.sill,chosen.range_,chosen.slope),mode='lines',name='Isotropic fit reference',line=dict(color='#5578db',width=2,dash='dot')))
    fig.update_layout(title=dict(text=label,x=.04),xaxis_title='h',yaxis_title='γ(h)',showlegend=False,margin=dict(l=42,r=12,t=48,b=38))
    return style_fig(fig,270)

def make_model_table(fits):
    rows=[]
    for f in fits:
        n=max(int(f.n_lags),1)
        k=1 if f.model=='Pure Nugget' else (2 if f.model=='Linear' else 3)
        rss=max(float(f.rss),1e-30)
        aic=n*np.log(rss/n)+2*k
        aicc=aic+(2*k*(k+1)/(n-k-1) if n>k+1 else np.nan)
        bic=n*np.log(rss/n)+k*np.log(n)
        rows.append({'Model':f.model,'RSS':f.rss,'Weighted objective':f.objective,'AICc':aicc,'BIC':bic,'Parameters (k)':k,'R²':f.r2,'Nugget C₀':f.nugget,'Sill C₀+C':f.sill,'Effective range':f.range_,'Linear slope':f.slope,'C/(C₀+C)':f.proportion,'Lags':f.n_lags,'Pairs':f.n_pairs,'Warning':f.warning})
    return pd.DataFrame(rows)


def make_directional_rose(summary):
    table=summary.get('table') if summary else None
    if table is None or table.empty: return None
    valid=table[np.isfinite(table['Azimuth (°)']) & np.isfinite(table['Effective range'])]
    if len(valid)<2: return None
    theta=valid['Azimuth (°)'].to_numpy(float); radius=valid['Effective range'].to_numpy(float)
    models=valid['Selected model'].astype(str).to_numpy()
    fig=go.Figure(go.Scatterpolar(r=np.r_[radius,radius[0]],theta=np.r_[theta,theta[0]],mode='lines+markers',fill='toself',line=dict(color='#167e9b',width=2.8),marker=dict(size=9,color='#0e9f9a',line=dict(color='white',width=1.4)),name='Directional effective range',customdata=np.r_[models,models[:1]],hovertemplate='Azimuth=%{theta:.0f}°<br>Effective range=%{r:.5g}<br>Model=%{customdata}<extra></extra>'))
    fig.update_layout(title='Directional continuity · effective range',polar=dict(bgcolor='#fbfdff',angularaxis=dict(direction='clockwise',rotation=90,showline=True,gridcolor='#e6edf4'),radialaxis=dict(showline=False,gridcolor='#e6edf4',rangemode='tozero')),showlegend=False,margin=dict(l=38,r=38,t=58,b=34))
    return style_fig(fig,420)


def _json_safe(value):
    if isinstance(value,dict): return {str(k):_json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [_json_safe(v) for v in value]
    if isinstance(value,np.ndarray): return _json_safe(value.tolist())
    if isinstance(value,pd.DataFrame): return _json_safe(value.to_dict(orient='records'))
    if isinstance(value,pd.Series): return _json_safe(value.to_dict())
    if isinstance(value,np.integer): return int(value)
    if isinstance(value,(np.floating,float)): return float(value) if np.isfinite(value) else None
    if isinstance(value,np.bool_): return bool(value)
    if value is pd.NA or value is pd.NaT: return None
    return value


def build_project_payload():
    coords=st.session_state.get('coords'); values=st.session_state.get('values')
    if coords is None or values is None: raise ValueError('Chưa có dữ liệu đã xác nhận để lưu project.')
    iso=st.session_state.get('iso'); directions=st.session_state.get('directions',{})
    fits=st.session_state.get('fits',[]); chosen=st.session_state.get('chosen_fit')
    summary=st.session_state.get('directional_summary')
    return _json_safe({'format':'VARIOGRAM_LAB_PROJECT','version':'5.0','dataset_title':st.session_state.get('dataset_title','Saved project'),'variable':st.session_state.get('var_name','Property'),'mode':st.session_state.get('mode','2D'),'coordinate_names':st.session_state.get('coordinate_names',list('XYZ'[:coords.shape[1]])),'transform':st.session_state.get('transform','Gốc (không biến đổi)'),'coords':coords,'values':values,'raw_values':st.session_state.get('raw_values'),'statistics':st.session_state.get('stats',{}),'lag_settings':st.session_state.get('lag_settings',{}),'isotropic_variogram':iso.to_dict(orient='records') if iso is not None else None,'directional_variograms':{str(k):v.to_dict(orient='records') for k,v in directions.items()},'fits':[f.dictionary() for f in fits],'chosen_fit':chosen.dictionary() if chosen is not None else None,'empirical_sill':st.session_state.get('empirical'),'directional_summary':{'table':summary['table'].to_dict(orient='records'),'major_azimuth':summary.get('major_azimuth'),'major_range':summary.get('major_range'),'minor_range':summary.get('minor_range'),'minor_major_ratio':summary.get('minor_major_ratio'),'note':summary.get('note')} if summary else None,'kriging_anisotropy':st.session_state.get('kriging_anisotropy',{})})


def restore_project(payload):
    if payload.get('format')!='VARIOGRAM_LAB_PROJECT': raise ValueError('Đây không phải tệp project VARIOGRAM LAB.')
    coords=np.asarray(payload.get('coords'),dtype=float); values=np.asarray(payload.get('values'),dtype=float)
    if coords.ndim!=2 or coords.shape[1] not in (1,2,3) or len(coords)!=len(values) or len(values)<3: raise ValueError('Cấu trúc tọa độ/thuộc tính trong project không hợp lệ.')
    names=list(payload.get('coordinate_names') or list('XYZ'[:coords.shape[1]]))
    if len(names)!=coords.shape[1]: names=list('XYZ'[:coords.shape[1]])
    var_name=str(payload.get('variable','Property')); frame=pd.DataFrame({names[i]:coords[:,i] for i in range(coords.shape[1])}); raw_payload=payload.get('raw_values')
    raw_values=np.asarray(raw_payload,dtype=float) if raw_payload is not None else (values.copy() if payload.get('transform',RAW)==RAW else None)
    if raw_values is not None and (raw_values.shape!=values.shape or not np.isfinite(raw_values).all()):
        raise ValueError('Dữ liệu gốc lưu trong project không hợp lệ.')
    frame[var_name]=raw_values if raw_values is not None else values
    title=str(payload.get('dataset_title','Saved project')); ds=Dataset(frame,title,'Saved VARIOGRAM LAB project','VARIOGRAM LAB Project')
    stats=payload.get('statistics') or {}; stats.update({'records':len(values),'excluded':int(stats.get('excluded',0)),'mean':float(np.mean(values)),'variance':float(np.var(values,ddof=1)) if len(values)>1 else 0.0,'dimension':coords.shape[1]})
    for key in ('geometry_rank','duplicates_averaged'): stats.setdefault(key,0)
    st.session_state.update(dataset=ds,upload_name=title,coords=coords,raw_values=raw_values,values=values,stats=stats,mode=str(payload.get('mode','2D')),var_name=var_name,coordinate_names=names,dataset_title=title,transform=str(payload.get('transform','Gốc (không biến đổi)')),lag_settings=payload.get('lag_settings') or {})
    iso=payload.get('isotropic_variogram'); st.session_state.iso=pd.DataFrame(iso) if iso else None
    directions={}
    for key,records in (payload.get('directional_variograms') or {}).items():
        try: parsed_key=float(key)
        except (TypeError,ValueError): parsed_key=key
        directions[parsed_key]=pd.DataFrame(records)
    st.session_state.directions=directions
    def make_fit(raw):
        if not raw: return None
        values=dict(raw)
        if 'range' in values: values['range_']=values.pop('range')
        return Fit(**values)
    fits=[make_fit(item) for item in payload.get('fits',[])]; fits=[item for item in fits if item is not None]
    chosen=make_fit(payload.get('chosen_fit'))
    if chosen is None and fits: chosen=fits[0]
    st.session_state.fits=fits; st.session_state.chosen_fit=chosen; st.session_state.empirical=payload.get('empirical_sill') or {}
    raw_summary=payload.get('directional_summary')
    if raw_summary: st.session_state.directional_summary={'table':pd.DataFrame(raw_summary.get('table',[])),'major_azimuth':raw_summary.get('major_azimuth'),'major_range':raw_summary.get('major_range'),'minor_range':raw_summary.get('minor_range'),'minor_major_ratio':raw_summary.get('minor_major_ratio'),'note':raw_summary.get('note','')}
    else: st.session_state.pop('directional_summary',None)
    if chosen is not None: st.session_state.selected_model=chosen.model
    if payload.get('kriging_anisotropy'): st.session_state.kriging_anisotropy=payload.get('kriging_anisotropy')
    else: st.session_state.pop('kriging_anisotropy',None)
    for key in ('grid','cv_df','cv_metrics','aniso','trend','neighborhood','neighborhood_meta','export_bytes','analysis_summary'): st.session_state.pop(key,None)


def build_export_zip():
    buf=io.BytesIO(); figures={}; tables={}; sheets={}
    coords=st.session_state.get('coords'); values=st.session_state.get('values')
    iso=st.session_state.get('iso'); dirs=st.session_state.get('directions',{}); fits=st.session_state.get('fits',[])
    chosen=st.session_state.get('chosen_fit'); cv=st.session_state.get('cv_df'); metrics=st.session_state.get('cv_metrics')
    grid=st.session_state.get('grid'); stats=st.session_state.get('stats',{}); var_name=st.session_state.get('var_name','Property')
    empirical=st.session_state.get('empirical',{}); aniso=st.session_state.get('aniso')
    trend=st.session_state.get('trend'); neighborhood=st.session_state.get('neighborhood')
    project=build_project_payload()
    if coords is not None and values is not None:
        names=st.session_state.get('coordinate_names',list('XYZ'[:coords.shape[1]])); clean=pd.DataFrame({names[i]:coords[:,i] for i in range(coords.shape[1])}); clean[var_name]=values
        raw=st.session_state.get('raw_values')
        if raw is not None: clean['Original_property']=raw
        sheets['Clean data']=clean; tables['Clean data']=clean
    if iso is not None: sheets['Isotropic variogram']=iso; tables['Isotropic variogram']=iso
    if dirs:
        directional=pd.concat([table.assign(Direction=str(key)) for key,table in dirs.items()],ignore_index=True)
        sheets['Directional variograms']=directional; tables['Directional variograms']=directional
    model_table=make_model_table(fits) if fits else pd.DataFrame()
    if len(model_table): sheets['Model comparison']=model_table; tables['Model comparison']=model_table
    summary=st.session_state.get('analysis_summary') or {}
    if summary:
        flat_summary=pd.DataFrame([{'Setting':str(k),'Value':json.dumps(_json_safe(v),ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else _json_safe(v)} for k,v in summary.items()])
        sheets['Summary']=flat_summary; tables['Summary']=flat_summary
    if cv is not None: sheets['Cross validation']=cv; tables['Cross validation']=cv
    if grid is not None:
        if len(grid)==3:
            d,p,sd=grid; grid_table=pd.DataFrame({'Depth':d,'Estimate':p,'Estimation_SD':sd})
        elif len(grid)==4:
            xx,yy,p,sd=grid; grid_table=pd.DataFrame({'X':xx.ravel(),'Y':yy.ravel(),'Estimate':p.ravel(),'Estimation_SD':sd.ravel()})
        else:
            xx,yy,zz,p,sd=grid; grid_table=pd.DataFrame({'X':xx.ravel(),'Y':yy.ravel(),'Z':zz.ravel(),'Estimate':p.ravel(),'Estimation_SD':sd.ravel()})
        sheets['Interpolation grid']=grid_table; tables['Interpolation grid']=grid_table
    if trend is not None and coords is not None:
        fitted,residual,trend_metrics,degree=trend
        trend_table=pd.DataFrame({f'Coordinate_{i+1}':coords[:,i] for i in range(coords.shape[1])}); trend_table['Observed']=values; trend_table['Trend']=fitted; trend_table['Residual']=residual
        sheets['Trend residuals']=trend_table; tables['Trend residuals']=trend_table
    if neighborhood is not None: sheets['Neighborhood']=neighborhood; tables['Neighborhood']=neighborhood
    directional_summary=st.session_state.get('directional_summary')
    if directional_summary and len(directional_summary.get('table',[])):
        sheets['Directional ranges']=directional_summary['table']; tables['Directional ranges']=directional_summary['table']
    def add_figure(zf,name,fig):
        if fig is None: return
        try:
            png=figure_bytes(fig,'png',240); zf.writestr(f'figures/{name}.png',png); figures[f'{name}.png']=png
        except Exception as exc: zf.writestr(f'figures/{name}_export_error.txt',str(exc))
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('project_v5.json',json.dumps(project,ensure_ascii=False,indent=2))
        zf.writestr('analysis_summary.json',json.dumps(_json_safe(summary),ensure_ascii=False,indent=2))
        if iso is not None: zf.writestr('isotropic_variogram.csv',iso.to_csv(index=False))
        for key,table in dirs.items(): zf.writestr(f'directional_{str(key).replace(" ","_")}.csv',table.to_csv(index=False))
        if len(model_table): zf.writestr('model_comparison.csv',model_table.to_csv(index=False))
        if cv is not None: zf.writestr('cross_validation.csv',cv.to_csv(index=False))
        if coords is not None and values is not None: zf.writestr('cleaned_data.csv',clean.to_csv(index=False))
        if grid is not None: zf.writestr('interpolation_results.csv',grid_table.to_csv(index=False))
        if trend is not None and coords is not None: zf.writestr('trend_residuals.csv',trend_table.to_csv(index=False))
        if neighborhood is not None: zf.writestr('neighborhood.csv',neighborhood.to_csv(index=False))
        if aniso is not None:
            surf,count,edges=aniso; centers=(edges[:-1]+edges[1:])/2; raw=[]
            for iy,yc in enumerate(centers):
                for ix,xc in enumerate(centers):
                    if count[iy,ix]>0: raw.append({'Delta_X':xc,'Delta_Y':yc,'Semivariance':surf[iy,ix],'Pair_count':int(count[iy,ix])})
            if raw: zf.writestr('anisotropy_surface.csv',pd.DataFrame(raw).to_csv(index=False))
        if iso is not None and chosen is not None:
            try: add_figure(zf,'variogram_diagnostics',plot_variograms(iso,dirs,chosen,var_name,float(stats.get('variance',np.nan)),empirical))
            except Exception as exc: zf.writestr('figures/variogram_export_error.txt',str(exc))
        if aniso is not None:
            try:
                surf,count,edges=aniso
                add_figure(zf,'anisotropy_surface',visual.surface_map(surf,count,edges,var_name,min_pairs=1,normalize=True,sample_variance=float(stats.get('variance',1.0)),palette='Scientific'))
            except Exception as exc: zf.writestr('figures/anisotropy_export_error.txt',str(exc))
        if grid is not None and coords is not None:
            try:
                if len(grid)==3: add_figure(zf,'depth_profile',visual.plot_profile(coords,values,grid,var_name))
                elif len(grid)==4: add_figure(zf,'interpolation_2d',visual.plot_map(coords,values,grid,var_name,palette='Scientific',mode='Smooth',lines=True))
                else:
                    add_figure(zf,'xyz_orthogonal_slices',visual.plot_volume_slices(grid,var_name,palette='Scientific',mode='Smooth',lines=True))
                    add_figure(zf,'xyz_3d_volume',visual.plot_volume_3d(grid,coords,values,var_name,mode='Smooth',percentile=65))
            except Exception as exc: zf.writestr('figures/interpolation_export_error.txt',str(exc))
        if trend is not None and coords is not None:
            try: fig,_=visual.trend_figure(coords,values,var_name,degree=int(trend[3])); add_figure(zf,'trend_diagnostics',fig)
            except Exception as exc: zf.writestr('figures/trend_export_error.txt',str(exc))
        if neighborhood is not None and coords is not None:
            try:
                meta=st.session_state.get('neighborhood_meta',{})
                fig,_=visual.neighborhood_figure(coords,values,np.asarray(meta.get('target',np.median(coords,axis=0))),k=int(meta.get('max_neighbors',12)),radius=meta.get('radius'),vertical_scale=float(meta.get('vertical_scale',1.0)),anisotropy_azimuth=meta.get('anisotropy_azimuth'),anisotropy_ratio=float(meta.get('anisotropy_ratio',1.0)),label=var_name,selected_indices=(neighborhood['Sample ID'].to_numpy(int)-1) if 'Sample ID' in neighborhood.columns else None)
                add_figure(zf,'neighborhood_geometry',fig)
            except Exception as exc: zf.writestr('figures/neighborhood_export_error.txt',str(exc))
        if cv is not None and metrics is not None:
            try: add_figure(zf,'cross_validation',visual.cv_figure(cv,metrics))
            except Exception as exc: zf.writestr('figures/cv_export_error.txt',str(exc))
        excel=build_excel_workbook(sheets) if sheets else b''
        if excel: zf.writestr('VARIOGRAM_LAB_V5_RESULTS.xlsx',excel)
        report_summary={'Dataset':st.session_state.get('dataset_title','—'),'Variable':var_name,'Dimension':st.session_state.get('mode','—'),'Samples':len(values) if values is not None else 0,'Mean':stats.get('mean'),'Sample variance':stats.get('variance'),'Selected model':chosen.model if chosen is not None else 'Not fitted','Nugget C0':chosen.nugget if chosen is not None else None,'Model sill C0+C':chosen.sill if chosen is not None else None,'Effective range':chosen.range_ if chosen is not None else None,'Lag settings':st.session_state.get('lag_settings',{}),'Cross-validation':metrics or 'Not run','Geometric anisotropy':{'major azimuth':directional_summary.get('major_azimuth') if directional_summary else None,'minor/major range ratio':directional_summary.get('minor_major_ratio') if directional_summary else None}}
        zf.writestr('VARIOGRAM_LAB_V5_REPORT.html',build_html_report(report_summary,figures,tables))
        zf.writestr('README_EXPORT.txt','VARIOGRAM LAB WEB V5 VIP export package\n1. HTML report: printable report with embedded figures.\n2. Excel workbook: multi-sheet analysis workbook.\n3. project_v5.json: reusable project with prepared coordinates, values and variogram fits.\n4. figures/: high-resolution PNG figures.\n5. CSV files: raw numeric outputs.\nVisual smoothing affects rendering only; it does not modify computed estimates or experimental variograms.\nThis independent implementation is not GS+ software. Validate assumptions and cross-validation before engineering use.\n')
    buf.seek(0); return buf.getvalue()

def make_trend(coords, values, degree=1):
    x=np.asarray(coords,float)
    centered=x-x.mean(axis=0)
    scale=np.std(centered,axis=0); scale[scale==0]=1
    u=centered/scale
    if x.shape[1]==1:
        terms=[np.ones(len(x)),u[:,0]]
        if degree==2: terms += [u[:,0]**2]
    elif x.shape[1]==2:
        terms=[np.ones(len(x)),u[:,0],u[:,1]]
        if degree==2: terms += [u[:,0]**2,u[:,0]*u[:,1],u[:,1]**2]
    else:
        terms=[np.ones(len(x)),u[:,0],u[:,1],u[:,2]]
        if degree==2: terms += [u[:,0]**2,u[:,1]**2,u[:,2]**2,u[:,0]*u[:,1],u[:,0]*u[:,2],u[:,1]*u[:,2]]
    A=np.column_stack(terms)
    beta=np.linalg.lstsq(A,values,rcond=None)[0]
    fitted=A@beta; residual=values-fitted
    ssr=float(np.sum(residual**2)); sst=float(np.sum((values-values.mean())**2))
    return fitted,residual,dict(R2=1-ssr/sst if sst>0 else np.nan,RMSE=float(np.sqrt(np.mean(residual**2))),coefficients=beta.tolist())

def make_trend_diagnostic_figs(coords, values, fitted, residual, var_name):
    """Create a spatial residual view and compact residual diagnostics."""
    coords=np.asarray(coords,float); values=np.asarray(values,float)
    fitted=np.asarray(fitted,float); residual=np.asarray(residual,float)
    n=len(values); limit=max(float(np.nanmax(np.abs(residual))),1e-12)
    colorscale=[[0,'#315b9b'],[0.5,'#f7f9fc'],[1,'#c65b55']]
    custom=np.column_stack((values,fitted,residual))

    if coords.shape[1]==1:
        order=np.argsort(coords[:,0])
        spatial=go.Figure()
        spatial.add_trace(go.Scatter(
            x=coords[:,0],y=values,mode='markers',name='Observed samples',
            marker=dict(size=9,color='#8294ad',line=dict(color='white',width=1)),
            customdata=custom,
            hovertemplate='Depth=%{x:.5g}<br>Observed=%{customdata[0]:.5g}<br>Trend=%{customdata[1]:.5g}<br>Residual=%{customdata[2]:.5g}<extra></extra>'
        ))
        spatial.add_trace(go.Scatter(
            x=coords[order,0],y=fitted[order],mode='lines',name='Fitted trend',
            line=dict(color='#d28b32',width=3),
            hovertemplate='Depth=%{x:.5g}<br>Fitted trend=%{y:.5g}<extra></extra>'
        ))
        spatial.update_layout(title='Depth observations and fitted trend',xaxis_title='Depth',yaxis_title=var_name)
    elif coords.shape[1]==2:
        magnitude=np.abs(residual)/limit
        spatial=go.Figure(go.Scatter(
            x=coords[:,0],y=coords[:,1],mode='markers',name='Trend residuals',
            marker=dict(
                size=8+7*magnitude,color=residual,colorscale=colorscale,
                cmin=-limit,cmax=limit,cmid=0,
                line=dict(color='white',width=1.1),
                colorbar=dict(title='Residual',thickness=13,len=.78,outlinewidth=0)
            ),
            customdata=custom,
            hovertemplate='X=%{x:.5g}<br>Y=%{y:.5g}<br>Observed=%{customdata[0]:.5g}<br>Fitted=%{customdata[1]:.5g}<br>Residual=%{customdata[2]:.5g}<extra></extra>'
        ))
        spatial.update_layout(
            title='Spatial distribution of trend residuals',
            xaxis_title='Coordinate X',yaxis_title='Coordinate Y',
            yaxis_scaleanchor='x',yaxis_scaleratio=1
        )
    else:
        spatial=go.Figure(go.Scatter3d(
            x=coords[:,0],y=coords[:,1],z=coords[:,2],mode='markers',
            name='3D trend residuals',
            marker=dict(
                size=5+4*np.abs(residual)/limit,color=residual,
                colorscale=colorscale,cmin=-limit,cmax=limit,cmid=0,
                line=dict(color='white',width=.5),
                colorbar=dict(title='Residual',thickness=13,len=.78,outlinewidth=0)
            ),
            customdata=custom,
            hovertemplate='X=%{x:.5g}<br>Y=%{y:.5g}<br>Z=%{z:.5g}<br>Observed=%{customdata[0]:.5g}<br>Fitted=%{customdata[1]:.5g}<br>Residual=%{customdata[2]:.5g}<extra></extra>'
        ))
        spatial.update_layout(
            title='XYZ spatial distribution of trend residuals',
            scene=dict(xaxis_title='X',yaxis_title='Y',zaxis_title='Z',aspectmode='data')
        )

    spatial.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='#fbfdff',
        font=dict(family='DM Sans, sans-serif',color='#233550',size=11),
        margin=dict(l=42,r=18,t=58,b=48),
        hoverlabel=dict(bgcolor='#10213d',font_color='white'),
        legend=dict(orientation='h',y=1.12,x=.02)
    )
    spatial.update_xaxes(showgrid=True,gridcolor='rgba(148,163,184,.18)',zeroline=False)
    if coords.shape[1] != 3:
        spatial.update_yaxes(showgrid=True,gridcolor='rgba(148,163,184,.18)',zeroline=False)

    diag=make_subplots(
        rows=1,cols=2,
        subplot_titles=('Residual vs fitted value','Residual distribution'),
        horizontal_spacing=.16
    )
    diag.add_trace(go.Scatter(
        x=fitted,y=residual,mode='markers',
        marker=dict(size=8,color='#287f9b',opacity=.82,line=dict(color='white',width=.8)),
        customdata=np.column_stack((values,np.arange(1,n+1))),
        hovertemplate='Fitted=%{x:.5g}<br>Residual=%{y:.5g}<br>Observed=%{customdata[0]:.5g}<br>Sample #%{customdata[1]:.0f}<extra></extra>',
        name='Residuals'
    ),row=1,col=1)
    diag.add_hline(y=0,line_dash='dash',line_color='#c65b55',line_width=1.4,row=1,col=1)
    diag.add_trace(go.Histogram(
        x=residual,nbinsx=max(8,min(28,int(np.sqrt(max(n,1))*2))),
        marker=dict(color='#5d8fc7',line=dict(color='white',width=1)),
        name='Frequency',hovertemplate='Residual range=%{x}<br>Count=%{y}<extra></extra>'
    ),row=1,col=2)
    diag.add_vline(x=0,line_dash='dash',line_color='#c65b55',line_width=1.4,row=1,col=2)
    diag.update_layout(
        barmode='overlay',showlegend=False,
        paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='#fbfdff',
        font=dict(family='DM Sans, sans-serif',color='#233550',size=10),
        margin=dict(l=42,r=16,t=54,b=48),
        hoverlabel=dict(bgcolor='#10213d',font_color='white')
    )
    diag.update_xaxes(showgrid=True,gridcolor='rgba(148,163,184,.18)')
    diag.update_yaxes(showgrid=True,gridcolor='rgba(148,163,184,.18)')
    diag.update_xaxes(title_text='Fitted value',row=1,col=1)
    diag.update_yaxes(title_text='Residual',row=1,col=1)
    diag.update_xaxes(title_text='Residual',row=1,col=2)
    diag.update_yaxes(title_text='Frequency',row=1,col=2)
    return spatial,diag


def make_neighborhood_figs(coords, values, target, tab, radius, var_name, *, anisotropy_azimuth=None, anisotropy_ratio=1.0, vertical_scale=1.0):
    """Visualize the exact selected neighborhood and its effective distances."""
    coords=np.asarray(coords,float); target=np.asarray(target,float)
    ids=tab['Sample ID'].to_numpy(int)-1
    selected=coords[ids]; labels=[f"#{i+1}" for i in ids]
    distances=tab['Distance'].to_numpy(float)

    if coords.shape[1]==1:
        order=np.argsort(coords[:,0])
        spatial=go.Figure()
        spatial.add_vrect(
            x0=target[0]-radius,x1=target[0]+radius,
            fillcolor='rgba(36,87,214,.08)',line_width=0,
            annotation_text='Search radius',annotation_position='top left'
        )
        spatial.add_trace(go.Scatter(
            x=coords[:,0],y=values,mode='markers',name='All samples',
            marker=dict(size=7,color='#c4cfdd',line=dict(color='white',width=.6)),
            hovertemplate='Depth=%{x:.5g}<br>Property=%{y:.5g}<extra></extra>'
        ))
        spatial.add_trace(go.Scatter(
            x=selected[:,0],y=values[ids],mode='markers+text',name='Selected neighbors',
            text=labels,textposition='top center',
            marker=dict(size=11,color=distances,colorscale='Blues',showscale=False,line=dict(color='white',width=1.2)),
            customdata=np.column_stack((distances,ids+1)),
            hovertemplate='Sample #%{customdata[1]:.0f}<br>Depth=%{x:.5g}<br>Property=%{y:.5g}<br>Distance=%{customdata[0]:.5g}<extra></extra>'
        ))
        spatial.add_vline(x=target[0],line_dash='dash',line_color='#c65b55',line_width=1.6)
        spatial.update_layout(title='Depth search neighborhood',xaxis_title='Depth',yaxis_title=var_name)
    elif coords.shape[1]==2:
        spatial=go.Figure()
        if anisotropy_azimuth is not None and anisotropy_ratio < 0.999:
            theta=np.radians(float(anisotropy_azimuth)); angle=np.linspace(0,2*np.pi,181)
            major=np.array([np.sin(theta),np.cos(theta)]); minor=np.array([np.cos(theta),-np.sin(theta)])
            ellipse=target[:2,None]+radius*np.outer(major,np.cos(angle))+radius*float(anisotropy_ratio)*np.outer(minor,np.sin(angle))
            spatial.add_trace(go.Scatter(x=ellipse[0],y=ellipse[1],mode='lines',name='Anisotropic search ellipse',line=dict(color='#d28b32',width=2,dash='dash'),fill='toself',fillcolor='rgba(210,139,50,.045)',hoverinfo='skip'))
        else:
            spatial.add_shape(type='circle',xref='x',yref='y',x0=target[0]-radius,x1=target[0]+radius,y0=target[1]-radius,y1=target[1]+radius,line=dict(color='#d28b32',width=1.6,dash='dash'),fillcolor='rgba(210,139,50,.035)')
        spatial.add_trace(go.Scatter(
            x=coords[:,0],y=coords[:,1],mode='markers',name='All samples',
            marker=dict(size=7,color='#c4cfdd',opacity=.72,line=dict(color='white',width=.5)),
            hovertemplate='X=%{x:.5g}<br>Y=%{y:.5g}<extra></extra>'
        ))
        connector_x=[];connector_y=[]
        for point in selected:
            connector_x.extend([target[0],point[0],None])
            connector_y.extend([target[1],point[1],None])
        spatial.add_trace(go.Scatter(
            x=connector_x,y=connector_y,mode='lines',name='Target-to-neighbor',
            line=dict(color='rgba(36,87,214,.35)',width=1.2),hoverinfo='skip'
        ))
        spatial.add_trace(go.Scatter(
            x=selected[:,0],y=selected[:,1],mode='markers+text',
            name='Selected neighbors',text=labels,textposition='top center',
            marker=dict(size=12,color=distances,colorscale='Blues',showscale=True,
                        colorbar=dict(title='Distance',thickness=11,len=.7,outlinewidth=0),
                        line=dict(color='white',width=1.2)),
            customdata=np.column_stack((distances,values[ids],ids+1)),
            hovertemplate='Sample #%{customdata[2]:.0f}<br>X=%{x:.5g}<br>Y=%{y:.5g}<br>Property=%{customdata[1]:.5g}<br>Distance=%{customdata[0]:.5g}<extra></extra>'
        ))
        spatial.add_trace(go.Scatter(
            x=[target[0]],y=[target[1]],mode='markers',name='Target location',
            marker=dict(size=16,color='#c65b55',symbol='star',line=dict(color='white',width=1.2)),
            hovertemplate='Target X=%{x:.5g}<br>Target Y=%{y:.5g}<extra></extra>'
        ))
        spatial.update_layout(
            title='XY search geometry · selected samples',
            xaxis_title='Coordinate X',yaxis_title='Coordinate Y',
            yaxis_scaleanchor='x',yaxis_scaleratio=1
        )
    else:
        spatial=go.Figure()
        theta=np.radians(float(anisotropy_azimuth or 0.0)); angle=np.linspace(0,2*np.pi,100)
        major=np.array([np.sin(theta),np.cos(theta)]); minor=np.array([np.cos(theta),-np.sin(theta)])
        for latitude in np.linspace(-np.pi/2,np.pi/2,7):
            ring=target[:2,None]+radius*np.cos(latitude)*np.outer(major,np.cos(angle))+radius*float(anisotropy_ratio)*np.cos(latitude)*np.outer(minor,np.sin(angle))
            zring=target[2]+(radius/max(float(vertical_scale),1e-12))*np.sin(latitude)*np.ones_like(angle)
            show_ellipsoid_legend = bool(np.isclose(latitude, -np.pi / 2))
            spatial.add_trace(go.Scatter3d(
                x=ring[0], y=ring[1], z=zring, mode='lines',
                name='Search ellipsoid' if show_ellipsoid_legend else None,
                showlegend=show_ellipsoid_legend,
                line=dict(color='rgba(210,139,50,.75)',width=2,dash='dash'),
                hoverinfo='skip'
            ))
        spatial.add_trace(go.Scatter3d(
            x=coords[:,0],y=coords[:,1],z=coords[:,2],mode='markers',
            name='All samples',marker=dict(size=3,color='#b9c5d4',opacity=.34),
            hovertemplate='X=%{x:.5g}<br>Y=%{y:.5g}<br>Z=%{z:.5g}<extra></extra>'
        ))
        line_x=[];line_y=[];line_z=[]
        for point in selected:
            line_x.extend([target[0],point[0],None])
            line_y.extend([target[1],point[1],None])
            line_z.extend([target[2],point[2],None])
        spatial.add_trace(go.Scatter3d(
            x=line_x,y=line_y,z=line_z,mode='lines',name='Target-to-neighbor',
            line=dict(color='rgba(36,87,214,.45)',width=3),hoverinfo='skip'
        ))
        spatial.add_trace(go.Scatter3d(
            x=selected[:,0],y=selected[:,1],z=selected[:,2],
            mode='markers',name='Selected neighbors',
            marker=dict(size=6,color=distances,colorscale='Blues',showscale=True,
                        colorbar=dict(title='Effective distance',thickness=11,len=.7)),
            customdata=np.column_stack((distances,values[ids],ids+1)),
            hovertemplate='Sample #%{customdata[2]:.0f}<br>X=%{x:.5g}<br>Y=%{y:.5g}<br>Z=%{z:.5g}<br>Property=%{customdata[1]:.5g}<br>Effective distance=%{customdata[0]:.5g}<extra></extra>'
        ))
        spatial.add_trace(go.Scatter3d(
            x=[target[0]],y=[target[1]],z=[target[2]],mode='markers',
            name='Target location',
            marker=dict(size=8,color='#c65b55',symbol='diamond',line=dict(color='white',width=1))
        ))
        spatial.update_layout(
            title='XYZ search neighborhood',
            scene=dict(xaxis_title='X',yaxis_title='Y',zaxis_title='Z',aspectmode='data')
        )

    spatial.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='#fbfdff',
        font=dict(family='DM Sans, sans-serif',color='#233550',size=10),
        margin=dict(l=38,r=18,t=58,b=44),
        hoverlabel=dict(bgcolor='#10213d',font_color='white'),
        legend=dict(orientation='h',y=1.12,x=.02)
    )
    spatial.update_xaxes(showgrid=True,gridcolor='rgba(148,163,184,.18)')
    if coords.shape[1] != 3:
        spatial.update_yaxes(showgrid=True,gridcolor='rgba(148,163,184,.18)')

    distance=go.Figure(go.Bar(
        x=distances,y=labels,orientation='h',
        marker=dict(
            color=distances,colorscale='Blues',
            line=dict(color='white',width=.8)
        ),
        customdata=np.column_stack((ids+1,values[ids])),
        hovertemplate='Sample #%{customdata[0]:.0f}<br>Distance=%{x:.5g}<br>Property=%{customdata[1]:.5g}<extra></extra>'
    ))
    distance.update_layout(
        title='Neighbor ranking · nearest first',
        xaxis_title='Effective distance',yaxis_title='Sample ID',
        yaxis=dict(autorange='reversed'),
        paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='#fbfdff',
        font=dict(family='DM Sans, sans-serif',color='#233550',size=10),
        margin=dict(l=48,r=16,t=58,b=44),showlegend=False
    )
    distance.update_xaxes(showgrid=True,gridcolor='rgba(148,163,184,.18)')
    distance.update_yaxes(showgrid=False)
    return spatial,distance


# Sidebar: file and analysis controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📐 VARIOGRAM LAB")
    st.caption("V5 VIP · QC + GRID · Build 2026-12-08-R4")
    upload=st.file_uploader('Mở dữ liệu',type=['dat','las','csv','tsv','txt','xlsx','xlsm'])
    project_upload=st.file_uploader('Mở project đã lưu (.json)',type=['json'],key='project_upload')
    st.markdown('---')
    st.markdown('**Quy trình phân tích**')
    st.markdown('1. Nạp dữ liệu và gán cột\n2. Tính Variogram & AutoFit\n3. Kiểm tra dị hướng\n4. Kriging / bản đồ\n5. Xu hướng & lân cận\n6. Cross-validation & xuất\n7. Co-kriging hai thuộc tính')
    st.markdown('---')
    palette_name=st.selectbox('Bảng màu bản đồ',list(PALETTE.keys()),index=0)
    st.caption('HYBRID UI · Sidebar tối, workspace sáng. Làm mượt chỉ tác động hiển thị, không thay đổi dữ liệu tính toán gốc.')

if project_upload is not None:
    project_signature=f'{project_upload.name}:{len(project_upload.getvalue())}'
    if st.session_state.get('project_signature') != project_signature:
        try:
            payload=json.loads(project_upload.getvalue().decode('utf-8-sig'))
            restore_project(payload)
            st.session_state.project_signature=project_signature
            st.success('Đã khôi phục project VARIOGRAM LAB V5.')
        except Exception as exc:
            st.error(f'Không thể mở project: {exc}')

if upload is not None:
    signature=(upload.name, hashlib.sha256(upload.getbuffer()).hexdigest())
    if st.session_state.get('upload_signature') != signature:
        try:
            suffix=Path(upload.name).suffix
            with tempfile.NamedTemporaryFile(suffix=suffix,delete=True) as tmp:
                tmp.write(upload.getvalue()); tmp.flush()
                ds=read_data(tmp.name)
            st.session_state.dataset=ds
            st.session_state.upload_name=upload.name
            st.session_state.upload_signature=signature
            for key in ['coords','raw_values','values','stats','iso','directions','fits','chosen_fit','manual_fit','grid','cv_df','cv_metrics','aniso','trend','neighborhood','export_bytes','analysis_summary','selected_model','directional_summary','kriging_anisotropy']:
                st.session_state.pop(key,None)
        except Exception as exc:
            st.error(f'Không đọc được tệp: {exc}')

# -----------------------------------------------------------------------------
# Main tabs
# -----------------------------------------------------------------------------
tabs=st.tabs(['01 · DỮ LIỆU','02 · VARIOGRAM & AUTOFIT','03 · ANISOTROPY','04 · KRIGING / BẢN ĐỒ','05 · XU HƯỚNG & LÂN CẬN','06 · KIỂM ĐỊNH & XUẤT','07 · CO-KRIGING'])

with tabs[0]:
    st.markdown('<div class="section-head">Data workspace</div><div class="section-sub">Kiểm tra định dạng, chọn đúng tọa độ và biến thuộc tính. Không dùng Porosity/Permeability làm tọa độ.</div>',unsafe_allow_html=True)
    ds=st.session_state.get('dataset')
    if ds is None:
        st.info('Tải tệp DAT / LAS / CSV / XLSX ở thanh bên trái để bắt đầu.')
    else:
        df=ds.frame; cols=list(df.columns)
        c1,c2,c3=st.columns([1.2,1,1])
        c1.metric('Dataset',st.session_state.get('upload_name',ds.title))
        c2.metric('Số bản ghi',f'{len(df):,}')
        c3.metric('Số cột',len(cols))
        first_name=str(cols[0]).strip().lower()
        first_is_depth=any(token in first_name for token in ['depth','dept','measured depth','md','tvd'])
        default_mode=0 if ds.format.startswith('LAS') or first_is_depth else 1
        mode=st.radio('Loại hình dữ liệu', ['1D · Depth','2D · XY','3D · XYZ'],horizontal=True,index=default_mode)
        transform=st.selectbox('Biến đổi thuộc tính ban đầu',TRANSFORMS,help='Có thể đổi và so sánh phương pháp ngay trong Advanced data QC sau khi xác nhận.')
        missing_text=st.text_input('Giá trị thiếu (phân cách bằng dấu phẩy)','-9999, -999, -999.25')
        try: missing=tuple(float(v.strip()) for v in missing_text.split(',') if v.strip())
        except Exception: missing=(-9999.,-999.,-999.25)
        if mode.startswith('1D'):
            depth_col=st.selectbox('Cột Depth / MD / TVD',cols,index=cols.index(guess_col(cols,['depth','md','tvd'])) if guess_col(cols,['depth','md','tvd']) in cols else 0)
            prop_col=st.selectbox('Thuộc tính cần phân tích',cols,index=cols.index(guess_col(cols,['porosity','poro','perm'])) if guess_col(cols,['porosity','poro','perm']) in cols else min(1,len(cols)-1))
            if st.button('XÁC NHẬN DỮ LIỆU 1D',type='primary',use_container_width=True):
                try:
                    coords,raw_values,stats=prepare_depth(ds,depth_col,prop_col,RAW,missing)
                    values,meta=transform_property(raw_values,transform)
                    stats=updated_stats(stats,values,meta)
                    st.session_state.update(coords=coords,raw_values=raw_values,values=values,stats=stats,mode='1D',var_name=prop_col,coordinate_names=['Depth'],dataset_title=ds.title,transform=transform)
                    for key in ['iso','directions','fits','chosen_fit','manual_fit','grid','cv_df','cv_metrics','aniso','trend','neighborhood','export_bytes','selected_model','directional_summary','kriging_anisotropy']: st.session_state.pop(key,None)
                    st.success(f'Đã chuẩn bị {len(values)} mẫu theo chiều sâu.')
                except Exception as exc: st.error(str(exc))
        elif mode.startswith('2D'):
            xcol=st.selectbox('X coordinate',cols,index=cols.index(guess_col(cols,['x','east','easting'])) if guess_col(cols,['x','east','easting']) in cols else 0)
            ycol=st.selectbox('Y coordinate',cols,index=cols.index(guess_col(cols,['y','north','northing'])) if guess_col(cols,['y','north','northing']) in cols else min(1,len(cols)-1))
            prop_col=st.selectbox('Thuộc tính Z (Porosity / Perm / ...)',cols,index=cols.index(guess_col(cols,['porosity','poro','perm'])) if guess_col(cols,['porosity','poro','perm']) in cols else min(2,len(cols)-1))
            if st.button('XÁC NHẬN DỮ LIỆU 2D',type='primary',use_container_width=True):
                try:
                    coords,raw_values,stats=prepare_xyz(ds,xcol,ycol,prop_col,RAW,missing)
                    values,meta=transform_property(raw_values,transform)
                    stats=updated_stats(stats,values,meta)
                    st.session_state.update(coords=coords,raw_values=raw_values,values=values,stats=stats,mode='2D',var_name=prop_col,coordinate_names=[xcol,ycol],dataset_title=ds.title,transform=transform)
                    for key in ['iso','directions','fits','chosen_fit','manual_fit','grid','cv_df','cv_metrics','aniso','trend','neighborhood','export_bytes','selected_model','directional_summary','kriging_anisotropy']: st.session_state.pop(key,None)
                    st.success(f'Đã chuẩn bị {len(values)} mẫu XY.')
                except Exception as exc: st.error(str(exc))
        else:
            xcol=st.selectbox('X coordinate',cols,index=cols.index(guess_col(cols,['x','east','easting'])) if guess_col(cols,['x','east','easting']) in cols else 0)
            ycol=st.selectbox('Y coordinate',cols,index=cols.index(guess_col(cols,['y','north','northing'])) if guess_col(cols,['y','north','northing']) in cols else min(1,len(cols)-1))
            zcoord=st.selectbox('Z coordinate thật (TVD / Elevation / Z)',cols,index=cols.index(guess_col(cols,['zcoord','tvd','elev','depth'])) if guess_col(cols,['zcoord','tvd','elev','depth']) in cols else min(2,len(cols)-1))
            prop_col=st.selectbox('Thuộc tính cần nội suy',cols,index=cols.index(guess_col(cols,['porosity','poro','perm'])) if guess_col(cols,['porosity','poro','perm']) in cols else min(3,len(cols)-1))
            if st.button('XÁC NHẬN DỮ LIỆU XYZ',type='primary',use_container_width=True):
                try:
                    coords,raw_values,stats=prepare_xyz(ds,xcol,ycol,prop_col,RAW,missing,coordinate_zcol=zcoord)
                    values,meta=transform_property(raw_values,transform)
                    stats=updated_stats(stats,values,meta)
                    st.session_state.update(coords=coords,raw_values=raw_values,values=values,stats=stats,mode='3D',var_name=prop_col,coordinate_names=[xcol,ycol,zcoord],dataset_title=ds.title,transform=transform)
                    for key in ['iso','directions','fits','chosen_fit','manual_fit','grid','cv_df','cv_metrics','aniso','trend','neighborhood','export_bytes','selected_model','directional_summary','kriging_anisotropy']: st.session_state.pop(key,None)
                    st.success(f'Đã chuẩn bị {len(values)} mẫu XYZ.')
                except Exception as exc: st.error(str(exc))
        if st.session_state.get('coords') is not None:
            st.markdown('#### Data quality summary')
            stats=st.session_state.stats
            cols_m=st.columns(5)
            for col,(lab,val) in zip(cols_m,[('Valid samples',stats['records']),('Excluded',stats['excluded']),('Mean',fmt(stats['mean'],5)),('Variance',fmt(stats['variance'],5)),('Dimension',st.session_state.mode)]):
                with col: metric_card(lab,str(val))
            if stats.get('geometry_warning'): st.warning(stats['geometry_warning'])
            qc_coords=st.session_state.get('coords')
            qc_values=st.session_state.get('values')
            qc=data_quality_summary(qc_coords,qc_values)
            st.markdown('### 01 · Kiểm tra phân phối chuẩn và biến đổi dữ liệu')
            raw=st.session_state.get('raw_values')
            if raw is None and st.session_state.get('transform') == RAW:
                raw=qc_values.copy()
                st.session_state.raw_values=raw
            if raw is None:
                st.warning('Phiên làm việc cũ chưa lưu dữ liệu gốc. Nhấn lại nút XÁC NHẬN DỮ LIỆU phía trên để mở chức năng biến đổi. Không biến đổi lần hai từ dữ liệu đã biến đổi.')
            else:
                st.caption('Thuộc tính: '+str(st.session_state.var_name)+' · Phương pháp đang dùng: '+st.session_state.get('transform',RAW))
                qc_key='qc_dist_'+hashlib.sha256(raw.tobytes()+qc_coords.tobytes()+str(st.session_state.var_name).encode()).hexdigest()[:16]
                choice,y,meta=qc_panel(raw,st.session_state.get('transform',RAW),qc_key)
                if st.button('Áp dụng biến đổi vào Variogram / Kriging',key=qc_key+'_apply',disabled=y is None,type='primary'):
                    st.session_state.update(values=y,stats=updated_stats(stats,y,meta),transform=choice)
                    for old in ('iso','directions','fits','chosen_fit','manual_fit','grid','cv_df','cv_metrics','aniso','trend','neighborhood','neighborhood_meta','export_bytes','analysis_summary','selected_model','directional_summary','kriging_anisotropy','empirical','lag_settings'):
                        st.session_state.pop(old,None)
                    st.rerun()
                data=pd.DataFrame(qc_coords,columns=st.session_state.coordinate_names)
                data['Original_property']=raw
                data['Active_property']=qc_values
                st.download_button('Tải dữ liệu gốc và đã biến đổi',data.to_csv(index=False).encode('utf-8-sig'),
                                   file_name='qc_transformed_data.csv',mime='text/csv',key=qc_key+'_export')
            st.markdown('### 02 · QC chất lượng dữ liệu đang dùng')
            q1,q2,q3,q4=st.columns(4)
            q1.metric('Ngoại lai IQR',f"{qc['iqr_outlier_count']:,}",'Chỉ cảnh báo, không tự xóa')
            q2.metric('Bản ghi trùng đã gộp',f"{int(stats.get('duplicates_averaged',0)):,}")
            q3.metric('Vị trí duy nhất',f"{qc['unique_locations']:,}")
            q4.metric('Hệ số biến thiên',fmt(qc['coefficient_of_variation'],4))
            with st.expander('Bảng thống kê chi tiết · QC',expanded=False):
                labels={'samples':'Số mẫu','duplicate_coordinate_records':'Bản ghi tọa độ trùng còn lại',
                        'unique_locations':'Số vị trí duy nhất','iqr_outlier_count':'Số mẫu bị gắn cờ IQR',
                        'q1':'Tứ phân vị Q1 (25%)','median':'Trung vị (50%)','q3':'Tứ phân vị Q3 (75%)',
                        'iqr_lower_fence':'Ngưỡng dưới IQR','iqr_upper_fence':'Ngưỡng trên IQR',
                        'minimum':'Giá trị nhỏ nhất','maximum':'Giá trị lớn nhất','mean':'Trung bình',
                        'standard_deviation':'Độ lệch chuẩn','coefficient_of_variation':'Hệ số biến thiên'}
                table=pd.DataFrame([{'Chỉ tiêu':label,'Giá trị':fmt(qc[k],6) if isinstance(qc[k],(float,np.floating)) else str(qc[k])}
                                    for k,label in labels.items() if k in qc])
                st.dataframe(table,hide_index=True,use_container_width=True)
                st.caption('Ngoại lai IQR chỉ được đánh dấu để xem xét; không tự động xóa mẫu.')
        with st.expander('Xem dữ liệu gốc'):
            st.dataframe(df.head(100),use_container_width=True,height=300)

with tabs[1]:
    st.markdown('<div class="section-head">Experimental variogram & model fitting</div><div class="section-sub">Một đồ thị isotropic lớn, các hướng riêng biệt và bảng so sánh mô hình được tách rõ để dễ đọc.</div>',unsafe_allow_html=True)
    coords=st.session_state.get('coords'); values=st.session_state.get('values')
    if coords is None: st.info('Hãy hoàn thành bước xác nhận dữ liệu ở tab 01 trước.')
    else:
        st.caption('Thang thuộc tính đang tính: '+st.session_state.get('transform',RAW))
        default_active,default_interval=default_lags(coords)
        a,b,c,d=st.columns(4)
        with a: active=st.number_input('Active lag distance',min_value=0.000001,value=float(default_active),format='%.6g')
        with b: interval=st.number_input('Lag class interval',min_value=0.000001,value=float(default_interval),format='%.6g')
        with c: min_pairs=st.number_input('Min pairs / lag',min_value=1,max_value=100000,value=3,step=1)
        with d: estimator=st.selectbox('Estimator',ESTIMATORS)
        with st.expander('Thiết lập nâng cao',expanded=False):
            e1,e2,e3,e4=st.columns(4)
            with e1: azimuth=st.number_input('Principal axis (° from North)',0.0,180.0,0.0,step=5.0)
            with e2: tolerance=st.number_input('Offset tolerance (°)',1.0,90.0,22.5,step=2.5)
            with e3: vertical_scale=st.number_input('3D vertical scale',0.01,100.0,1.0,step=0.1)
            with e4: dip_tolerance=st.number_input('3D dip tolerance (°)',1.0,90.0,22.5,step=2.5)
            weight_mode=st.selectbox('Least-squares weighting',WEIGHTS)
            screen=st.checkbox('Sàng lọc lag ít cặp khi FIT (không xóa dữ liệu gốc)',value=False)
            sparse=st.slider('Ngưỡng hỗ trợ tương đối (%)',5,100,30)/100
            plateau_tol=st.slider('Plateau stability tolerance (%)',5,40,16)/100
        if st.button('TÍNH VARIOGRAM + AUTOFIT 7 MÔ HÌNH',type='primary',use_container_width=True):
            try:
                iso=variogram(coords,values,active,interval,min_pairs=int(min_pairs),estimator=estimator,vertical_scale=vertical_scale)
                iso=screen_unstable_lags(iso,enabled=screen,relative_support=sparse)
                fits=fit_all(iso,weight_mode)
                dirs={}
                if coords.shape[1]>=2:
                    for az in DIRECTIONS:
                        dirs[az]=variogram(coords,values,active,interval,azimuth=az,angle_tolerance=tolerance,min_pairs=int(min_pairs),estimator=estimator,vertical_scale=vertical_scale,direction='horizontal' if coords.shape[1]==3 else 'all',dip_tolerance=dip_tolerance)
                    if coords.shape[1]==3:
                        dirs['Vertical']=variogram(coords,values,active,interval,min_pairs=int(min_pairs),estimator=estimator,vertical_scale=vertical_scale,direction='vertical',dip_tolerance=dip_tolerance)
                empirical=estimate_empirical_sill(iso,tolerance=plateau_tol)
                directional_summary=directional_range_summary(dirs,weight_mode) if dirs else None
                st.session_state.pop('manual_fit',None); st.session_state.pop('selected_model',None)
                st.session_state.update(iso=iso,directions=dirs,fits=fits,chosen_fit=fits[0],empirical=empirical,directional_summary=directional_summary,weight_mode=weight_mode,
                    lag_settings={'active_lag':active,'interval':interval,'min_pairs':int(min_pairs),'estimator':estimator,'weight_mode':weight_mode,'screen':screen,'sparse_ratio':sparse,'plateau_tolerance':plateau_tol,'vertical_scale':vertical_scale})
                st.session_state.pop('grid',None); st.session_state.pop('cv_df',None)
                st.success('Đã tính Variogram và tối ưu 7 mô hình.')
            except Exception as exc: st.error(str(exc))
        iso=st.session_state.get('iso'); fits=st.session_state.get('fits')
        if iso is not None and fits:
            model_names=[f.model for f in fits]
            model_options=model_names + (['Manual fit'] if st.session_state.get('manual_fit') is not None else [])
            selected=st.selectbox('Mô hình đang xem / dùng cho nội suy',model_options,index=0,key='selected_model')
            chosen=st.session_state.manual_fit if selected=='Manual fit' else next(f for f in fits if f.model==selected)
            st.session_state.chosen_fit=chosen
            emp=st.session_state.get('empirical',{})
            m1,m2,m3,m4,m5=st.columns(5)
            for col,(lab,val,note) in zip([m1,m2,m3,m4,m5],[('Best model',chosen.model,'Theo objective đã chọn'),('R²',fmt(chosen.r2,4),'Độ phù hợp trên các lag được fit'),('Nugget',fmt(chosen.nugget,5),'C₀'),('Model sill',fmt(chosen.sill,5),'C₀ + C; nếu có'),('Effective range',fmt(chosen.range_,5),'Theo quy ước model')]):
                with col:
                    with st.container(): metric_card(lab,val,note)
            st.plotly_chart(make_variogram_fig(iso,chosen,st.session_state.stats['variance'],emp,st.session_state.var_name),use_container_width=True,config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'png','scale':3}})
            if emp and emp.get('found'):
                st.success(f"Plateau ứng viên: γ ≈ {fmt(emp['value'])}; các lag {emp['lag_ids']}. Đây là ứng viên theo tiêu chí ổn định, không phải sill đã được xác nhận độc lập.")
            else:
                st.warning('Chưa nhận diện được plateau thực nghiệm ổn định. Không ép một sill thực nghiệm; vẫn có thể so sánh sill của các mô hình fitted.')
            if st.session_state.get('directions'):
                st.markdown('#### Directional variograms')
                ditems=list(st.session_state.directions.items())
                for start in range(0,len(ditems),2):
                    cols2=st.columns(2)
                    for col,(az,tab) in zip(cols2,ditems[start:start+2]):
                        with col:
                            label=f'{az:.0f}° · north azimuth' if isinstance(az,(int,float)) else str(az)
                            st.plotly_chart(make_direction_fig(tab,label,chosen,st.session_state.var_name),use_container_width=True,config={'displaylogo':False})
                summary=st.session_state.get('directional_summary')
                if summary and len(summary.get('table',[])):
                    st.markdown('#### Geometric anisotropy · directional range diagnostics')
                    st.dataframe(summary['table'].style.format(precision=5,na_rep='—'),use_container_width=True,hide_index=True)
                    if summary.get('minor_major_ratio') is not None:
                        a1,a2,a3=st.columns(3)
                        a1.metric('Major azimuth',f"{summary['major_azimuth']:.1f}°",'Clockwise from North')
                        a2.metric('Major effective range',fmt(summary['major_range'],5))
                        a3.metric('Minor / major ratio',fmt(summary['minor_major_ratio'],4))
                        rose=make_directional_rose(summary)
                        if rose is not None: st.plotly_chart(rose,use_container_width=True,config={'displaylogo':False})
                    st.caption(summary.get('note','Directional ranges are diagnostic candidates, not a jointly fitted anisotropic model.'))
            with st.expander('Model comparison · full AutoFit table',expanded=True):
                st.dataframe(make_model_table(fits).style.format(precision=6,na_rep='—'),use_container_width=True,height=260)
                st.caption('AutoFit sắp xếp theo weighted objective đã chọn; R², RSS, số lag và cảnh báo cần được đọc cùng nhau, không chỉ dựa vào một chỉ số.')
            with st.expander('Manual model fitting · chỉnh tham số thủ công', expanded=False):
                st.caption('Dùng khi muốn kiểm tra một bộ Nugget / Sill / Range khác AutoFit. Linear cần slope; Pure Nugget chỉ cần Nugget.')
                mm1,mm2,mm3,mm4,mm5=st.columns(5)
                with mm1: manual_model=st.selectbox('Model',MODEL_NAMES,key='manual_model_web')
                with mm2: manual_nugget=st.number_input('Nugget C₀',min_value=0.0,value=float(chosen.nugget),format='%.7g',key='manual_nugget_web')
                with mm3: manual_sill=st.number_input('Sill C₀+C',min_value=0.0,value=float(chosen.sill if chosen.sill is not None else max(chosen.nugget,st.session_state.stats['variance'])),format='%.7g',key='manual_sill_web')
                with mm4: manual_range=st.number_input('Effective range',min_value=0.000001,value=float(chosen.range_ if chosen.range_ is not None else max(active,1.0)),format='%.7g',key='manual_range_web')
                with mm5: manual_slope=st.number_input('Linear slope',min_value=0.0,value=float(chosen.slope if chosen.slope is not None else 0.001),format='%.7g',key='manual_slope_web')
                if st.button('APPLY MANUAL FIT'):
                    try:
                        mf=fit_manual(iso,manual_model,manual_nugget,manual_sill,manual_range,manual_slope,st.session_state.get('weight_mode','Không trọng số'))
                        st.session_state.manual_fit=mf
                        st.success(f'Manual fit đã tính: {mf.model}, R²={fmt(mf.r2,5)}.')
                    except Exception as exc: st.error(str(exc))
                if st.session_state.get('manual_fit') is not None:
                    mf=st.session_state.manual_fit
                    st.write({'Model':mf.model,'Nugget':mf.nugget,'Sill':mf.sill,'Range':mf.range_,'Slope':mf.slope,'RSS':mf.rss,'R²':mf.r2})
                    st.caption('Để dùng bộ tham số này cho Kriging, chọn “Manual fit” tại danh sách Mô hình đang xem ở phía trên.')
            with st.expander('Lag / semivariance / pair-count table'):
                st.dataframe(iso,use_container_width=True,height=300)

with tabs[2]:
    st.markdown('<div class="section-head">Anisotropy diagnostics</div><div class="section-sub">Experimental ΔX–ΔY semivariogram surface và mật độ cặp điểm hỗ trợ. Đây không phải bản đồ nội suy thuộc tính.</div>',unsafe_allow_html=True)
    coords=st.session_state.get('coords'); values=st.session_state.get('values')
    if coords is None or coords.shape[1]==1:
        st.info('Bản đồ dị hướng ΔX–ΔY cần dữ liệu có tọa độ XY thực.')
    else:
        q1,q2,q3=st.columns(3)
        with q1: bins=st.slider('Bins each axis',9,61,31,2)
        with q2: min_support=st.number_input('Minimum pair support / cell',1,100,3)
        with q3: max_lag_surface=st.number_input('Maximum lag',min_value=0.0001,value=float(default_lags(coords)[0]),format='%.5g')
        vband=None
        if coords.shape[1]==3:
            vband=st.number_input('Vertical band |ΔZ| max',min_value=0.0001,value=float(max(np.ptp(coords[:,2])*.15,0.0001)),format='%.5g')

        view_mode=st.radio(
            'Surface rendering',
            ['Bề mặt mượt (nội suy hiển thị)','Ô lag thực nghiệm (giá trị gốc)'],
            horizontal=True,
            key='aniso_display_mode'
        )
        show_raw_bins=st.checkbox(
            'Hiện tâm các ô lag thực nghiệm trên bề mặt mượt',
            value=False,
            key='aniso_show_raw_bins'
        )
        if st.button('TẠO ANISOTROPY MAP',type='primary'):
            try:
                surf,count,edges=variogram_surface(coords,values,max_lag_surface,int(bins),int(min_support),vband)
                st.session_state.aniso=(surf,count,edges)
            except Exception as exc:
                st.error(str(exc))

        if st.session_state.get('aniso') is not None:
            surf,count,edges=st.session_state.aniso
            centers=(edges[:-1]+edges[1:])/2
            supported=np.isfinite(surf)&(count>=int(min_support))
            m1,m2,m3=st.columns(3)
            m1.metric('Ô lag đủ hỗ trợ',f'{int(supported.sum()):,} / {surf.size:,}')
            m2.metric('Số cặp vector ±Δ',f'{int(count.sum()):,}')
            m3.metric('N pairs lớn nhất / ô',f'{int(count.max()) if count.size else 0:,}')

            smooth_ready=False
            if view_mode.startswith('Bề mặt mượt'):
                try:
                    fx,fy,smooth,sx,sy,support_smooth,valid_bins,raw_centers=build_anisotropy_display(
                        surf,count,edges,int(min_support),resolution=300
                    )
                    smooth_ready=True
                    st.caption(
                        'Bề mặt màu được nội suy từ các ô lag đủ hỗ trợ và chỉ phục vụ hiển thị. '
                        'Vùng trắng là nơi không đủ dữ liệu để nội suy đáng tin cậy; '
                        'các giá trị thực nghiệm gốc và N pairs không bị thay đổi.'
                    )
                except Exception as exc:
                    st.warning(f'Không thể dựng bề mặt mượt với cấu hình hiện tại: {exc} Đang hiển thị các ô lag thực nghiệm.')

            if smooth_ready:
                f1=go.Figure()
                f1.add_trace(go.Heatmap(
                    x=fx,y=fy,z=smooth,colorscale=PALETTE[palette_name],
                    zsmooth='best',hoverongaps=False,
                    colorbar=dict(
                        title='γ(Δh)',thickness=13,len=.78,outlinewidth=0,
                        tickfont=dict(size=10)
                    ),
                    hovertemplate='ΔX=%{x:.4g}<br>ΔY=%{y:.4g}<br>γ hiển thị=%{z:.5g}<extra></extra>'
                ))
                f1.add_trace(go.Contour(
                    x=fx,y=fy,z=smooth,ncontours=12,showscale=False,
                    contours=dict(coloring='lines',showlabels=False),
                    line=dict(color='rgba(255,255,255,0.42)',width=.65),
                    hoverinfo='skip'
                ))
                if show_raw_bins and int(valid_bins.sum())>0:
                    raw_x,raw_y=np.meshgrid(raw_centers,raw_centers)
                    raw_custom=np.column_stack((surf[valid_bins],count[valid_bins]))
                    f1.add_trace(go.Scatter(
                        x=raw_x[valid_bins],y=raw_y[valid_bins],
                        mode='markers',name='Ô lag thực nghiệm',
                        marker=dict(size=5,color='rgba(255,255,255,0.96)',line=dict(color='#263b53',width=.8)),
                        customdata=raw_custom,
                        hovertemplate='ΔX=%{x:.4g}<br>ΔY=%{y:.4g}<br>γ thực nghiệm=%{customdata[0]:.5g}<br>N pairs=%{customdata[1]:.0f}<extra></extra>'
                    ))
                f2=go.Figure()
                f2.add_trace(go.Heatmap(
                    x=sx,y=sy,z=support_smooth,colorscale='Blues',
                    zsmooth='best',zmin=0,hoverongaps=False,
                    colorbar=dict(
                        title='Mật độ cặp',thickness=13,len=.78,outlinewidth=0,
                        tickfont=dict(size=10)
                    ),
                    hovertemplate='ΔX=%{x:.4g}<br>ΔY=%{y:.4g}<br>Mật độ hỗ trợ=%{z:.2f}<extra></extra>'
                ))
                f2.add_trace(go.Contour(
                    x=sx,y=sy,z=support_smooth,ncontours=8,showscale=False,
                    contours=dict(coloring='lines',showlabels=False),
                    line=dict(color='rgba(255,255,255,0.58)',width=.65),
                    hoverinfo='skip'
                ))
                surface_title='Bề mặt bán phương sai thực nghiệm · hiển thị mượt'
                support_title='Mật độ cặp điểm hỗ trợ · hiển thị mượt'
                support_note='Màu thể hiện mật độ hỗ trợ đã làm mượt; số cặp nguyên gốc vẫn được giữ trong bảng bên dưới.'
            else:
                f1=go.Figure(go.Heatmap(
                    x=centers,y=centers,z=surf,colorscale=PALETTE[palette_name],
                    colorbar=dict(title='γ(Δh)',thickness=13,len=.78,outlinewidth=0),
                    hovertemplate='ΔX=%{x:.4g}<br>ΔY=%{y:.4g}<br>γ thực nghiệm=%{z:.5g}<extra></extra>'
                ))
                f2=go.Figure(go.Heatmap(
                    x=centers,y=centers,z=count,colorscale='Blues',
                    colorbar=dict(title='N pairs',thickness=13,len=.78,outlinewidth=0),
                    hovertemplate='ΔX=%{x:.4g}<br>ΔY=%{y:.4g}<br>N pairs=%{z:.0f}<extra></extra>'
                ))
                surface_title='Bề mặt bán phương sai · ô lag gốc'
                support_title='Mật độ cặp điểm · số đếm gốc'
                support_note='Đây là số cặp nguyên gốc trong từng ô lag, không phải lớp dữ liệu đã làm mượt.'

            for fig in (f1,f2):
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='#fbfdff',
                    font=dict(family='DM Sans, sans-serif',color='#233550',size=11),
                    margin=dict(l=48,r=22,t=58,b=52),
                    hoverlabel=dict(bgcolor='#10213d',font_color='white'),
                    showlegend=False,hovermode='closest'
                )
                fig.update_xaxes(
                    title_text='Độ lệch theo X · ΔX',showgrid=True,
                    gridcolor='rgba(148,163,184,0.16)',zeroline=True,
                    zerolinecolor='rgba(100,116,139,0.48)',linecolor='#d8e0eb',
                    ticks='outside',tickfont=dict(size=10)
                )
                fig.update_yaxes(
                    title_text='Độ lệch theo Y · ΔY',showgrid=True,
                    gridcolor='rgba(148,163,184,0.16)',zeroline=True,
                    zerolinecolor='rgba(100,116,139,0.48)',linecolor='#d8e0eb',
                    ticks='outside',tickfont=dict(size=10),
                    scaleanchor='x',scaleratio=1
                )
            f1.update_layout(title=dict(text=surface_title,x=.03,xanchor='left',font=dict(size=15)))
            f2.update_layout(title=dict(text=support_title,x=.03,xanchor='left',font=dict(size=15)))

            chart_left,chart_right=st.columns([1.08,1],gap='large')
            with chart_left:
                st.markdown('**01 · SEMIVARIANCE FIELD**')
                st.caption('Trường bán phương sai theo vector dịch chuyển ΔX–ΔY.')
                st.plotly_chart(
                    style_fig(f1,540),use_container_width=True,
                    config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'png','scale':3}}
                )
            with chart_right:
                st.markdown('**02 · PAIR SUPPORT**')
                st.caption(support_note)
                st.plotly_chart(
                    style_fig(f2,540),use_container_width=True,
                    config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'png','scale':3}}
                )
            if smooth_ready:
                st.caption(
                    'Lưu ý: bề mặt mượt dùng RBF thin-plate spline và làm mịn hiển thị. '
                    'Vùng trắng được giữ lại khi thiếu hỗ trợ; không ngoại suy tùy tiện. '
                    'Semivariance và N pairs thực nghiệm không bị thay đổi.'
                )

            with st.expander('Bảng ô lag thực nghiệm · γ(Δh) và N pairs',expanded=False):
                raw_rows=[]
                for iy,yc in enumerate(centers):
                    for ix,xc in enumerate(centers):
                        if count[iy,ix]>0:
                            raw_rows.append({'ΔX':xc,'ΔY':yc,'Semivariance γ':surf[iy,ix],'N pairs':int(count[iy,ix])})
                if raw_rows:
                    st.dataframe(pd.DataFrame(raw_rows),use_container_width=True,height=280)
                else:
                    st.info('Không có cặp dữ liệu trong miền lag đã chọn.')

with tabs[3]:
    st.markdown('<div class="section-head">Spatial interpolation studio</div><div class="section-sub">Kriging / IDW với estimate và uncertainty tách riêng. Dữ liệu 1D chỉ tạo profile theo Depth.</div>',unsafe_allow_html=True)
    coords=st.session_state.get('coords'); values=st.session_state.get('values'); fit=st.session_state.get('chosen_fit')
    if coords is None or fit is None: st.info('Cần chạy Variogram & AutoFit trước khi nội suy.')
    else:
        st.caption('Kết quả và SD ở thang '+st.session_state.get('transform',RAW)+'; chưa back-transform sang đơn vị gốc.')
        method_options=['Ordinary Kriging','IDW'] if fit.model=='Linear' else ['Ordinary Kriging','Simple Kriging','IDW']
        method=st.selectbox('Interpolation method',method_options)
        aniso_info=st.session_state.get('directional_summary') or {}
        default_az=float(aniso_info.get('major_azimuth') or 0.0)
        default_ratio=float(aniso_info.get('minor_major_ratio') or 1.0)
        anisotropy_azimuth=None; anisotropy_ratio=1.0; use_anisotropy=False
        if coords.shape[1]>=2:
            use_anisotropy=st.checkbox('Apply geometric anisotropy to the search metric',value=bool(aniso_info.get('minor_major_ratio')))
            if use_anisotropy:
                ac1,ac2=st.columns(2)
                with ac1: anisotropy_azimuth=st.number_input('Major direction azimuth (° from North)',0.0,180.0,float(default_az),step=5.0)
                with ac2: anisotropy_ratio=st.slider('Minor / major range ratio',0.1,1.0,float(np.clip(default_ratio,0.1,1.0)),0.05)
                st.caption('The minor-axis coordinate is scaled by 1 / ratio for distance calculations. Map axes and reported coordinates remain in original units; search radius uses the effective metric.')
        st.session_state.kriging_anisotropy={'enabled':bool(use_anisotropy),'azimuth':anisotropy_azimuth,'ratio':float(anisotropy_ratio)}
        nbh=st.slider('Number of neighbors',3,min(40,len(values)),min(12,len(values)))
        power=st.number_input('IDW power',0.5,5.0,2.0,0.25)
        radius_txt=st.text_input('Search radius (để trống = không giới hạn)','')
        radius=float(radius_txt) if radius_txt.strip() else None
        if coords.shape[1] in (2,3):
            dim = coords.shape[1]
            bounds = [(10,160), (10,160)] if dim == 2 else [(4,35), (4,35), (3,20)]
            defaults = (90,90) if dim == 2 else (14,14,8)
            axes = st.session_state.coordinate_names
            groups = well_groups(coords, st.session_state.get('dataset'), axes)
            _, counts, _ = grid_controls(coords, axes, bounds, defaults,
                                         f'map_grid_{dim}', margin=.05 if dim == 2 else 0., groups=groups)
            if dim == 3 and np.prod(counts) > 25000:
                st.warning('Lưới vượt 25.000 nút; giảm NX, NY hoặc NZ trước khi chạy thể tích.')
            if st.session_state.get('map_grid_counts', counts) != counts:
                for out in ('grid', 'export_bytes'):
                    st.session_state.pop(out,None)
            st.session_state.map_grid_counts = counts
        if coords.shape[1]==1:
            nx=st.slider('Profile resolution',50,300,250,10)
            if st.button('RUN 1D DEPTH KRIGING',type='primary'):
                try:
                    grid=create_profile(coords,values,fit,nx=nx,neighbors=nbh,method=method,power=power,max_radius=radius)
                    st.session_state.grid=grid
                except Exception as exc: st.error(str(exc))
            if st.session_state.get('grid') is not None:
                dep,pred,sd=st.session_state.grid
                fig=go.Figure()
                fig.add_trace(go.Scatter(x=dep,y=pred,mode='lines',name='Estimated profile',line=dict(color='#2457d6',width=3),fill='tozeroy',fillcolor='rgba(36,87,214,.08)'))
                fig.add_trace(go.Scatter(x=coords[:,0],y=values,mode='markers',name='Observed samples',marker=dict(color='#0e9f9a',size=7,line=dict(color='white',width=1))))
                if np.isfinite(sd).any():
                    fig.add_trace(go.Scatter(x=dep,y=pred+1.96*sd,mode='lines',line=dict(width=0),showlegend=False,hoverinfo='skip'))
                    fig.add_trace(go.Scatter(x=dep,y=pred-1.96*sd,mode='lines',line=dict(width=0),fill='tonexty',fillcolor='rgba(14,159,154,.13)',name='Approx. 95% interval'))
                fig.update_layout(title='1D property profile vs depth',xaxis_title='Depth',yaxis_title=st.session_state.var_name,legend=dict(orientation='h',y=1.12))
                st.plotly_chart(style_fig(fig,540),use_container_width=True)
        elif coords.shape[1]==2:
            nx, ny = counts
            if st.button('RUN 2D KRIGING / IDW',type='primary'):
                with st.spinner('Đang nội suy lưới 2D...'):
                    try: st.session_state.grid=create_map(coords,values,fit,nx=nx,ny=ny,neighbors=nbh,method=method,power=power,max_radius=radius,anisotropy_azimuth=anisotropy_azimuth,anisotropy_ratio=anisotropy_ratio)
                    except Exception as exc: st.error(str(exc))
            if st.session_state.get('grid') is not None:
                st.markdown('#### High-resolution 2D maps')
                st.caption('Contour rendering uses display-only interpolation; the exported grid values remain unchanged.')
                fig2d=visual.plot_map(coords,values,st.session_state.grid,st.session_state.var_name,palette=palette_name,mode='Smooth',lines=True)
                fig2d.set_dpi(190)
                st.pyplot(fig2d,use_container_width=True)
                if not np.isfinite(st.session_state.grid[3]).any(): st.info('IDW không cung cấp kriging estimation SD.')
        else:
            nx, ny, nz = counts
            zscale=st.number_input('Vertical distance scale (Z)',0.01,100.0,float(st.session_state.get('lag_settings',{}).get('vertical_scale',1.0)),0.1)
            if st.button('RUN XYZ 3D VOLUME',type='primary'):
                with st.spinner('Đang tính thể tích XYZ 3D...'):
                    try: st.session_state.grid=create_volume(coords,values,fit,nx=nx,ny=ny,nz=nz,neighbors=nbh,method=method,power=power,max_radius=radius,vertical_scale=zscale,anisotropy_azimuth=anisotropy_azimuth,anisotropy_ratio=anisotropy_ratio)
                    except Exception as exc: st.error(str(exc))
            if st.session_state.get('grid') is not None:
                xx,yy,zz,pred,sd=st.session_state.grid
                st.markdown('#### Smooth XYZ volume visualization')
                st.caption('The 3D renderer uses the actual XYZ grid. Orthogonal slices and isosurfaces are visualization layers; the voxel table remains the numerical result.')
                slice_fig=visual.plot_volume_slices(st.session_state.grid,st.session_state.var_name,palette=palette_name,mode='Smooth',lines=True)
                slice_fig.set_dpi(190)
                st.pyplot(slice_fig,use_container_width=True)
                volume_fig=visual.plot_volume_3d(st.session_state.grid,coords,values,st.session_state.var_name,mode='Smooth',percentile=65)
                volume_fig.set_dpi(180)
                st.pyplot(volume_fig,use_container_width=True)
                if np.all(np.isfinite(pred)) and pred.size<=25000 and np.ptp(pred)>0:
                    iso3=go.Figure(go.Isosurface(x=xx.ravel(),y=yy.ravel(),z=zz.ravel(),value=pred.ravel(),colorscale=PALETTE[palette_name],isomin=float(np.nanpercentile(pred,25)),isomax=float(np.nanpercentile(pred,90)),surface_count=5,caps=dict(x_show=False,y_show=False,z_show=False),opacity=.24,colorbar=dict(title=st.session_state.var_name)))
                    iso3.add_trace(go.Scatter3d(x=coords[:,0],y=coords[:,1],z=coords[:,2],mode='markers',name='Observed samples',marker=dict(size=3,color='#182b49')))
                    iso3.update_layout(title='Interactive XYZ isosurface · observed samples',scene=dict(xaxis_title='X',yaxis_title='Y',zaxis_title='Z',aspectmode='data'),height=680,margin=dict(l=0,r=0,t=60,b=0),template='plotly_white')
                    st.plotly_chart(iso3,use_container_width=True)
                elif not np.isfinite(pred).any():
                    st.warning('Không có voxel hợp lệ trong vùng tìm kiếm. Hãy tăng bán kính hoặc số điểm lân cận.')
                else:
                    st.info('Interactive isosurface yêu cầu lưới đầy đủ không có voxel thiếu; các mặt cắt và volume view vẫn khả dụng.')

        if coords.shape[1] in (2,3):
            def run_grid_level(shape):
                kwargs = dict(nx=shape[0],ny=shape[1],neighbors=nbh,method=method,power=power,
                              max_radius=radius,anisotropy_azimuth=anisotropy_azimuth,anisotropy_ratio=anisotropy_ratio)
                if dim == 2:
                    result = create_map(coords,values,fit,**kwargs)
                else:
                    result = create_volume(coords,values,fit,nz=shape[2],vertical_scale=zscale,**kwargs)
                return np.column_stack([x.ravel() for x in result[:dim]]), result[dim].ravel()
            sensitivity_signature = (hashlib.sha256(coords.tobytes()+values.tobytes()).hexdigest(),
                                     repr(fit),method,nbh,power,radius,anisotropy_azimuth,anisotropy_ratio,
                                     zscale if dim==3 else 1.)
            sensitivity_panel(run_grid_level,coords,axes,counts,bounds,[st.session_state.var_name],
                              f'map_sensitivity_{dim}',sensitivity_signature,margin=.05 if dim==2 else 0.,
                              cap=25000 if dim==3 else 25600)

with tabs[4]:
    st.markdown('<div class="section-head">Trend & search neighborhood</div><div class="section-sub">Tách xu hướng quy mô lớn khỏi phần dư; đánh giá chất lượng mô hình và xác định các mẫu hỗ trợ quanh vị trí mục tiêu.</div>',unsafe_allow_html=True)
    coords=st.session_state.get('coords'); values=st.session_state.get('values')
    if coords is None:
        st.info('Hãy chuẩn bị dữ liệu ở tab 01.')
    else:
        st.markdown('### 01 · Spatial trend analysis')
        trend_controls,trend_action=st.columns([1,1.15],gap='large')
        with trend_controls:
            deg=st.radio(
                'Bậc đa thức xu hướng',
                [1,2],horizontal=True,
                format_func=lambda v:'Bậc 1 · tuyến tính' if v==1 else 'Bậc 2 · bậc hai'
            )
        with trend_action:
            st.markdown('<div style="height:27px"></div>',unsafe_allow_html=True)
            run_trend=st.button('FIT SPATIAL TREND',type='primary',use_container_width=True)
        if run_trend:
            try:
                fitted,resid,metrics=make_trend(coords,values,deg)
                st.session_state.trend=(fitted,resid,metrics,deg)
            except Exception as exc:
                st.error(str(exc))
        if st.session_state.get('trend') is not None:
            fitted,resid,metrics,degree=st.session_state.trend
            n=len(values); d=coords.shape[1]
            parameter_count=1+d+(d*(d+1)//2 if degree==2 else 0)
            adjusted_r2=(
                1-(1-metrics['R2'])*(n-1)/(n-parameter_count)
                if n>parameter_count and np.isfinite(metrics['R2']) else np.nan
            )
            m1,m2,m3,m4=st.columns(4)
            with m1: metric_card('Trend R²',fmt(metrics['R2'],5),'Mức độ giải thích biến thiên')
            with m2: metric_card('Adjusted R²',fmt(adjusted_r2,5),'Có hiệu chỉnh số tham số')
            with m3: metric_card('Residual RMSE',fmt(metrics['RMSE'],5),'Sai số trên đơn vị thuộc tính')
            with m4: metric_card('Sample count',f'{n:,}',f'{parameter_count} hệ số mô hình')
            spatial_fig,diag_fig=make_trend_diagnostic_figs(
                coords,values,fitted,resid,st.session_state.var_name
            )
            left,right=st.columns([1.12,1],gap='large')
            with left:
                st.markdown('**01A · SPATIAL RESIDUAL FIELD**')
                st.caption('Mỗi điểm là một mẫu đo thực tế; màu biểu diễn phần dư (giá trị quan sát − giá trị xu hướng).')
                st.plotly_chart(
                    style_fig(spatial_fig,510),use_container_width=True,
                    config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'png','scale':3}}
                )
            with right:
                st.markdown('**01B · RESIDUAL DIAGNOSTICS**')
                st.caption('Kiểm tra phần dư quanh mức 0 và phân bố sai số; không nội suy thêm giữa các điểm mẫu.')
                st.plotly_chart(
                    style_fig(diag_fig,510),use_container_width=True,
                    config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'png','scale':3}}
                )
            with st.expander('Hệ số mô hình xu hướng · Trend coefficients'):
                st.json(metrics['coefficients'])
                st.caption('Các tọa độ đầu vào được chuẩn hóa trước khi hồi quy; hệ số ở đây thuộc hệ tọa độ chuẩn hóa.')
        else:
            st.caption('Chọn bậc đa thức và chạy FIT SPATIAL TREND để xem bản đồ phần dư cùng các chỉ số đánh giá.')

        st.divider()
        st.markdown('### 02 · Search neighborhood')
        st.caption('Xác định vị trí mục tiêu, bán kính tìm kiếm và số mẫu lân cận tối đa. Kết quả được xếp theo khoảng cách hiệu dụng.')
        with st.container(border=True):
            target_col,settings_col=st.columns([1.08,1],gap='large')
            names=['Depth'] if coords.shape[1]==1 else (['X','Y'] if coords.shape[1]==2 else ['X','Y','Z'])
            defaults=np.median(coords,axis=0)
            target=[]
            with target_col:
                st.markdown('**Target location**')
                target_cols=st.columns(len(names))
                for col,name,val in zip(target_cols,names,defaults):
                    with col:
                        target.append(st.number_input(
                            f'Target {name}',value=float(val),format='%.6g',key=f'neigh_target_{name}'
                        ))
            with settings_col:
                st.markdown('**Search parameters**')
                radius=st.number_input(
                    'Search radius',min_value=0.000001,
                    value=float(max(np.ptp(coords,axis=0).max()*.15,1e-5)),
                    format='%.6g',key='neigh_radius'
                )
                max_neighbors=st.slider(
                    'Maximum neighbors',1,min(50,len(values)),min(12,len(values)),
                    key='neigh_max_neighbors'
                )
                balanced_search=st.checkbox('Balanced sector / octant search',value=True,help='Ưu tiên phân bố mẫu theo các hướng quanh điểm mục tiêu để tránh chọn quá nhiều mẫu cùng một phía.')
                neighborhood_scale=1.0
                if coords.shape[1]==3:
                    neighborhood_scale=st.number_input(
                        'Vertical distance scale',0.01,100.0,
                        float(st.session_state.get('lag_settings',{}).get('vertical_scale',1.0)),
                        0.1,key='neigh_vertical_scale'
                    )
            run_search=st.button(
                'FIND NEIGHBORING SAMPLES',type='primary',
                use_container_width=True
            )
        if run_search:
            try:
                search_target=np.asarray(target,dtype=float).copy()
                kriging_aniso=st.session_state.get('kriging_anisotropy',{})
                search_az=kriging_aniso.get('azimuth') if kriging_aniso.get('enabled') else None
                search_ratio=float(kriging_aniso.get('ratio',1.0)) if kriging_aniso.get('enabled') else 1.0
                if balanced_search:
                    idx,dist,sectors=balanced_neighbor_search(coords,search_target,k=min(max_neighbors,len(values)),radius=radius,vertical_scale=neighborhood_scale,anisotropy_azimuth=search_az,anisotropy_ratio=search_ratio)
                    ok=np.ones(len(idx),dtype=bool)
                else:
                    search_coords=_metric_coords(coords,neighborhood_scale,search_az,search_ratio)
                    search_target_metric=_metric_coords(search_target.reshape(1,-1),neighborhood_scale,search_az,search_ratio)[0]
                    tree=cKDTree(search_coords)
                    dist,idx=tree.query(search_target_metric,k=min(max_neighbors,len(values)),distance_upper_bound=radius)
                    dist=np.atleast_1d(dist); idx=np.atleast_1d(idx)
                    ok=np.isfinite(dist)&(idx<len(values))
                    sectors=np.full(len(idx),'Nearest',dtype=object)
                if ok.any():
                    tab=pd.DataFrame({'Sample ID':idx[ok]+1,'Distance':dist[ok],'Sector':sectors[ok],'Property':values[idx[ok]]})
                    for j,nm in enumerate(names):
                        tab[nm]=coords[idx[ok],j]
                    st.session_state.neighborhood=tab.sort_values('Distance').reset_index(drop=True)
                    st.session_state.neighborhood_meta={
                        'target':np.asarray(target,dtype=float).tolist(),
                        'radius':float(radius),'vertical_scale':float(neighborhood_scale),
                        'max_neighbors':int(max_neighbors),'balanced':bool(balanced_search),'anisotropy_azimuth':search_az,'anisotropy_ratio':search_ratio
                    }
                else:
                    st.session_state.neighborhood=pd.DataFrame()
                    st.session_state.neighborhood_meta={
                        'target':np.asarray(target,dtype=float).tolist(),
                        'radius':float(radius),'vertical_scale':float(neighborhood_scale),
                        'max_neighbors':int(max_neighbors),'balanced':bool(balanced_search),'anisotropy_azimuth':search_az,'anisotropy_ratio':search_ratio
                    }
            except Exception as exc:
                st.error(f'Không thể tìm kiếm lân cận: {exc}')

        tab=st.session_state.get('neighborhood')
        meta=st.session_state.get('neighborhood_meta')
        if tab is not None and meta is not None:
            if len(tab):
                nearest=float(tab['Distance'].min())
                mean_distance=float(tab['Distance'].mean())
                coverage=nearest/float(meta['radius'])*100 if meta['radius']>0 else np.nan
                st.markdown('**Search results**')
                r1,r2,r3,r4=st.columns(4)
                with r1: metric_card('Neighbors found',f"{len(tab)} / {meta['max_neighbors']}",'Mẫu nằm trong bán kính')
                with r2: metric_card('Nearest distance',fmt(nearest,5),'Khoảng cách hiệu dụng nhỏ nhất')
                with r3: metric_card('Mean distance',fmt(mean_distance,5),'Trung bình các mẫu được chọn')
                with r4: metric_card('Nearest / radius',f'{coverage:.1f}%','Mức sử dụng bán kính')
                spatial_neigh,distance_neigh=make_neighborhood_figs(
                    coords,values,meta['target'],tab,meta['radius'],st.session_state.var_name,
                    anisotropy_azimuth=meta.get('anisotropy_azimuth'),anisotropy_ratio=float(meta.get('anisotropy_ratio',1.0)),vertical_scale=float(meta.get('vertical_scale',1.0))
                )
                map_col,dist_col=st.columns([1.18,0.82],gap='large')
                with map_col:
                    st.markdown('**02A · SEARCH GEOMETRY**')
                    st.plotly_chart(
                        style_fig(spatial_neigh,500),use_container_width=True,
                        config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'png','scale':3}}
                    )
                with dist_col:
                    st.markdown('**02B · NEIGHBOR RANKING**')
                    st.plotly_chart(
                        style_fig(distance_neigh,500),use_container_width=True,
                        config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'png','scale':3}}
                    )
                if coords.shape[1]==3:
                    st.caption(
                        'Khoảng cách được tính với hệ số hiệu chỉnh phương đứng đã chọn. '
                        'Biểu đồ XYZ hiển thị tọa độ hình học gốc; màu và thứ hạng dùng khoảng cách hiệu dụng.'
                    )
                with st.expander('Bảng mẫu lân cận · chi tiết tọa độ và thuộc tính'):
                    display_tab=tab.copy()
                    display_tab['Distance']=display_tab['Distance'].map(lambda v:fmt(v,7))
                    display_tab['Property']=display_tab['Property'].map(lambda v:fmt(v,7))
                    st.dataframe(display_tab,use_container_width=True,hide_index=True)
            else:
                st.info('Không tìm thấy mẫu nào trong bán kính đã chọn. Hãy tăng bán kính hoặc kiểm tra tọa độ mục tiêu.')
        else:
            st.caption('Chưa có kết quả tìm kiếm. Nhập vị trí mục tiêu và chạy FIND NEIGHBORING SAMPLES để hiển thị vùng lân cận.')

with tabs[5]:
    if st.session_state.get('transform',RAW) in ADAPTIVE:
        st.warning('Kiểm định hiện tại có điều kiện trên phép biến đổi đã fit toàn bộ mẫu; chưa phải kiểm định độc lập end-to-end. Không dùng p-value hay RMSE này để tuyên bố độ chính xác ngoài mẫu.')
    st.caption('Sai số kiểm định ở thang '+st.session_state.get('transform',RAW))
    st.markdown('<div class="section-head">Cross-validation & export center</div><div class="section-sub">Leave-one-out validation và gói kết quả có thể tải về để lưu trữ hoặc đưa vào báo cáo.</div>',unsafe_allow_html=True)
    coords=st.session_state.get('coords'); values=st.session_state.get('values'); fit=st.session_state.get('chosen_fit')
    if coords is None or fit is None: st.info('Cần chạy Variogram & AutoFit trước.')
    else:
        neighbors=st.slider('CV neighbors',3,min(40,len(values)),min(12,len(values)),key='cv_nbh')
        cv_methods=['Ordinary Kriging','IDW'] if fit.model=='Linear' else ['Ordinary Kriging','Simple Kriging','IDW']
        cv_method=st.selectbox('CV method',cv_methods,key='cv_method')
        if st.button('RUN LEAVE-ONE-OUT CROSS-VALIDATION',type='primary',use_container_width=True):
            with st.spinner('Đang chạy LOOCV...'):
                try:
                    ka=st.session_state.get('kriging_anisotropy',{})
                    cv,metrics=leave_one_out(coords,values,fit,neighbors=neighbors,method=cv_method,vertical_scale=st.session_state.get('lag_settings',{}).get('vertical_scale',1.0),anisotropy_azimuth=ka.get('azimuth') if ka.get('enabled') else None,anisotropy_ratio=float(ka.get('ratio',1.0)) if ka.get('enabled') else 1.0)
                    st.session_state.cv_df=cv; st.session_state.cv_metrics=metrics
                except Exception as exc: st.error(str(exc))
        if st.session_state.get('cv_metrics'):
            met=st.session_state.cv_metrics
            cols=st.columns(4)
            for col,(lab,val) in zip(cols,[('N',met['n']),('ME',fmt(met['ME'],5)),('MAE',fmt(met['MAE'],5)),('RMSE',fmt(met['RMSE'],5))]):
                with col: metric_card(lab,str(val))
            cols=st.columns(4)
            for col,(lab,val) in zip(cols,[('Predictive R²',fmt(met['R2_predict'],5)),('Correlation',fmt(met.get('Correlation'),5)),('Mean standardized error',fmt(met.get('Mean_standardized_error'),5)),('RMS standardized error',fmt(met.get('RMS_standardized_error'),5))]):
                with col: metric_card(lab,str(val))
            cv=st.session_state.cv_df
            cvfig=visual.cv_figure(cv,met); cvfig.set_dpi(190)
            st.pyplot(cvfig,use_container_width=True)
            st.caption('For Kriging, RMS standardized error near 1 and mean standardized error near 0 are useful calibration checks; interpret them together with bias, RMSE and spatial residual patterns. IDW does not provide kriging standard deviations.')
            with st.expander('LOOCV records'): st.dataframe(cv,use_container_width=True)
        st.markdown('#### Save project and download analysis package')
        try:
            project_bytes=json.dumps(build_project_payload(),ensure_ascii=False,indent=2).encode('utf-8')
            st.download_button('SAVE / DOWNLOAD PROJECT (.JSON)',data=project_bytes,file_name='VARIOGRAM_LAB_V5_PROJECT.json',mime='application/json',use_container_width=True)
        except Exception as exc:
            st.caption(f'Project export unavailable: {exc}')
        if st.button('BUILD RESULT PACKAGE',type='primary'):
            try:
                st.session_state.analysis_summary={'dataset':st.session_state.get('dataset_title'),'variable':st.session_state.get('var_name'),'mode':st.session_state.get('mode'),'statistics':st.session_state.get('stats'),'lag_settings':st.session_state.get('lag_settings'),'selected_model':fit.dictionary(),'cross_validation':st.session_state.get('cv_metrics'),'directional_anisotropy':st.session_state.get('directional_summary'),'kriging_anisotropy':st.session_state.get('kriging_anisotropy'),'notes':'Independent V5 VIP engine. Confirm coordinate assignments and geostatistical assumptions before using results.'}
                st.session_state.export_bytes=build_export_zip()
                st.success('Đã đóng gói kết quả.')
            except Exception as exc: st.error(str(exc))
        if st.session_state.get('export_bytes'):
            st.download_button('⬇ DOWNLOAD VARIOGRAM RESULTS (.ZIP)',data=st.session_state.export_bytes,file_name='VARIOGRAM_LAB_WEB_RESULTS.zip',mime='application/zip',use_container_width=True)

st.markdown('<div style="margin-top:24px;padding:12px 2px;border-top:1px solid #e1e8f0;color:#7b8798;font-size:11px">VARIOGRAM LAB WEB · V5 VIP · Independent geostatistics implementation · Always validate coordinate mapping, variogram assumptions and cross-validation before using results in engineering decisions.</div>',unsafe_allow_html=True)

with tabs[6]:
    if ds is None:
        render_cokriging(None, [], None, (), PALETTE[palette_name])
    else:
        mapped = [depth_col] if mode.startswith('1D') else [xcol, ycol]
        if mode.startswith('3D'):
            mapped.append(zcoord)
        render_cokriging(ds, mapped, prop_col, missing, PALETTE[palette_name])
