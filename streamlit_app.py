# -*- coding: utf-8 -*-
"""VARIOGRAM LAB WEB - Streamlit front-end for the V4.1 geostatistics engine."""
from __future__ import annotations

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
    DIRECTIONS, MODEL_NAMES, Dataset, create_map, create_profile, create_volume,
    default_lags, estimate_empirical_sill, fit_all, fit_manual, leave_one_out,
    model_gamma, prepare_depth, prepare_xyz, read_data, screen_unstable_lags,
    variogram, variogram_surface,
)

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
TRANSFORMS = ['Gốc (không biến đổi)', 'log10', 'ln', 'sqrt', 'Rank / (N+1)', 'Median indicator (Z >= median)', 'Normal score (rankit)']
WEIGHTS = ['Không trọng số', 'Theo số cặp N(h)', 'Theo sqrt(N)', 'Ưu tiên khoảng cách ngắn']
ESTIMATORS = ['Classical', 'Cressie-Hawkins (robust)']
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
        rows.append({'Model':f.model,'RSS':f.rss,'Weighted objective':f.objective,'R²':f.r2,'Nugget C₀':f.nugget,'Sill C₀+C':f.sill,'Effective range':f.range_,'Linear slope':f.slope,'C/(C₀+C)':f.proportion,'Lags':f.n_lags,'Pairs':f.n_pairs,'Warning':f.warning})
    return pd.DataFrame(rows)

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


def make_neighborhood_figs(coords, values, target, tab, radius, var_name):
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
        spatial.add_shape(
            type='circle',xref='x',yref='y',
            x0=target[0]-radius,x1=target[0]+radius,
            y0=target[1]-radius,y1=target[1]+radius,
            line=dict(color='#d28b32',width=1.6,dash='dash'),
            fillcolor='rgba(210,139,50,.035)'
        )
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


def build_export_zip():
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('analysis_summary.json',json.dumps(st.session_state.get('analysis_summary',{}),ensure_ascii=False,indent=2,default=str))
        iso=st.session_state.get('iso')
        if iso is not None: zf.writestr('isotropic_variogram.csv',iso.to_csv(index=False))
        dirs=st.session_state.get('directions',{})
        for key,df in dirs.items(): zf.writestr(f'directional_{str(key).replace(" ","_")}.csv',df.to_csv(index=False))
        fits=st.session_state.get('fits',[])
        if fits: zf.writestr('model_comparison.csv',make_model_table(fits).to_csv(index=False))
        cv=st.session_state.get('cv_df')
        if cv is not None: zf.writestr('cross_validation.csv',cv.to_csv(index=False))
        grid=st.session_state.get('grid')
        if grid is not None:
            if len(grid)==3:
                d,p,sd=grid; tab=pd.DataFrame({'Depth':d,'Estimate':p,'Estimation_SD':sd})
            elif len(grid)==4:
                xx,yy,p,sd=grid; tab=pd.DataFrame({'X':xx.ravel(),'Y':yy.ravel(),'Estimate':p.ravel(),'Estimation_SD':sd.ravel()})
            else:
                xx,yy,zz,p,sd=grid; tab=pd.DataFrame({'X':xx.ravel(),'Y':yy.ravel(),'Z':zz.ravel(),'Estimate':p.ravel(),'Estimation_SD':sd.ravel()})
            zf.writestr('interpolation_results.csv',tab.to_csv(index=False))
        coords=st.session_state.get('coords'); vals=st.session_state.get('values')
        if coords is not None:
            names=['Depth'] if coords.shape[1]==1 else (['X','Y'] if coords.shape[1]==2 else ['X','Y','Zcoord'])
            data={k:coords[:,i] for i,k in enumerate(names)}; data['Property']=vals
            zf.writestr('cleaned_data.csv',pd.DataFrame(data).to_csv(index=False))
    buf.seek(0); return buf.getvalue()

# -----------------------------------------------------------------------------
# Sidebar: file and analysis controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📐 VARIOGRAM LAB")
    st.caption("V4.1 engine · Web interface")
    upload=st.file_uploader('Mở dữ liệu',type=['dat','las','csv','tsv','txt','xlsx','xlsm'])
    st.markdown('---')
    st.markdown('**Quy trình phân tích**')
    st.markdown('1. Nạp dữ liệu và gán cột\n2. Tính Variogram & AutoFit\n3. Kiểm tra dị hướng\n4. Kriging / bản đồ\n5. Xu hướng & lân cận\n6. Cross-validation & xuất')
    st.markdown('---')
    palette_name=st.selectbox('Bảng màu bản đồ',list(PALETTE.keys()),index=0)
    st.caption('HYBRID UI · Sidebar tối, workspace sáng. Làm mượt chỉ tác động hiển thị, không thay đổi dữ liệu tính toán gốc.')

if upload is not None:
    signature=f'{upload.name}:{len(upload.getvalue())}'
    if st.session_state.get('upload_signature') != signature:
        try:
            suffix=Path(upload.name).suffix
            with tempfile.NamedTemporaryFile(suffix=suffix,delete=True) as tmp:
                tmp.write(upload.getvalue()); tmp.flush()
                ds=read_data(tmp.name)
            st.session_state.dataset=ds
            st.session_state.upload_name=upload.name
            st.session_state.upload_signature=signature
            for key in ['coords','values','stats','iso','directions','fits','chosen_fit','manual_fit','grid','cv_df','cv_metrics','aniso','trend','neighborhood','export_bytes','analysis_summary','selected_model']:
                st.session_state.pop(key,None)
        except Exception as exc:
            st.error(f'Không đọc được tệp: {exc}')

# -----------------------------------------------------------------------------
# Main tabs
# -----------------------------------------------------------------------------
tabs=st.tabs(['01 · DỮ LIỆU','02 · VARIOGRAM & AUTOFIT','03 · ANISOTROPY','04 · KRIGING / BẢN ĐỒ','05 · XU HƯỚNG & LÂN CẬN','06 · KIỂM ĐỊNH & XUẤT'])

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
        transform=st.selectbox('Biến đổi thuộc tính',TRANSFORMS)
        missing_text=st.text_input('Giá trị thiếu (phân cách bằng dấu phẩy)','-9999, -999, -999.25')
        try: missing=tuple(float(v.strip()) for v in missing_text.split(',') if v.strip())
        except Exception: missing=(-9999.,-999.,-999.25)
        if mode.startswith('1D'):
            depth_col=st.selectbox('Cột Depth / MD / TVD',cols,index=cols.index(guess_col(cols,['depth','md','tvd'])) if guess_col(cols,['depth','md','tvd']) in cols else 0)
            prop_col=st.selectbox('Thuộc tính cần phân tích',cols,index=cols.index(guess_col(cols,['porosity','poro','perm'])) if guess_col(cols,['porosity','poro','perm']) in cols else min(1,len(cols)-1))
            if st.button('XÁC NHẬN DỮ LIỆU 1D',type='primary',use_container_width=True):
                try:
                    coords,values,stats=prepare_depth(ds,depth_col,prop_col,transform,missing)
                    st.session_state.update(coords=coords,values=values,stats=stats,mode='1D',var_name=prop_col,coordinate_names=['Depth'],dataset_title=ds.title,transform=transform)
                    for key in ['iso','directions','fits','chosen_fit','manual_fit','grid','cv_df','cv_metrics','aniso','trend','neighborhood','export_bytes','selected_model']: st.session_state.pop(key,None)
                    st.success(f'Đã chuẩn bị {len(values)} mẫu theo chiều sâu.')
                except Exception as exc: st.error(str(exc))
        elif mode.startswith('2D'):
            xcol=st.selectbox('X coordinate',cols,index=cols.index(guess_col(cols,['x','east','easting'])) if guess_col(cols,['x','east','easting']) in cols else 0)
            ycol=st.selectbox('Y coordinate',cols,index=cols.index(guess_col(cols,['y','north','northing'])) if guess_col(cols,['y','north','northing']) in cols else min(1,len(cols)-1))
            prop_col=st.selectbox('Thuộc tính Z (Porosity / Perm / ...)',cols,index=cols.index(guess_col(cols,['porosity','poro','perm'])) if guess_col(cols,['porosity','poro','perm']) in cols else min(2,len(cols)-1))
            if st.button('XÁC NHẬN DỮ LIỆU 2D',type='primary',use_container_width=True):
                try:
                    coords,values,stats=prepare_xyz(ds,xcol,ycol,prop_col,transform,missing)
                    st.session_state.update(coords=coords,values=values,stats=stats,mode='2D',var_name=prop_col,coordinate_names=[xcol,ycol],dataset_title=ds.title,transform=transform)
                    for key in ['iso','directions','fits','chosen_fit','manual_fit','grid','cv_df','cv_metrics','aniso','trend','neighborhood','export_bytes','selected_model']: st.session_state.pop(key,None)
                    st.success(f'Đã chuẩn bị {len(values)} mẫu XY.')
                except Exception as exc: st.error(str(exc))
        else:
            xcol=st.selectbox('X coordinate',cols,index=cols.index(guess_col(cols,['x','east','easting'])) if guess_col(cols,['x','east','easting']) in cols else 0)
            ycol=st.selectbox('Y coordinate',cols,index=cols.index(guess_col(cols,['y','north','northing'])) if guess_col(cols,['y','north','northing']) in cols else min(1,len(cols)-1))
            zcoord=st.selectbox('Z coordinate thật (TVD / Elevation / Z)',cols,index=cols.index(guess_col(cols,['zcoord','tvd','elev','depth'])) if guess_col(cols,['zcoord','tvd','elev','depth']) in cols else min(2,len(cols)-1))
            prop_col=st.selectbox('Thuộc tính cần nội suy',cols,index=cols.index(guess_col(cols,['porosity','poro','perm'])) if guess_col(cols,['porosity','poro','perm']) in cols else min(3,len(cols)-1))
            if st.button('XÁC NHẬN DỮ LIỆU XYZ',type='primary',use_container_width=True):
                try:
                    coords,values,stats=prepare_xyz(ds,xcol,ycol,prop_col,transform,missing,coordinate_zcol=zcoord)
                    st.session_state.update(coords=coords,values=values,stats=stats,mode='3D',var_name=prop_col,coordinate_names=[xcol,ycol,zcoord],dataset_title=ds.title,transform=transform)
                    for key in ['iso','directions','fits','chosen_fit','manual_fit','grid','cv_df','cv_metrics','aniso','trend','neighborhood','export_bytes','selected_model']: st.session_state.pop(key,None)
                    st.success(f'Đã chuẩn bị {len(values)} mẫu XYZ.')
                except Exception as exc: st.error(str(exc))
        if st.session_state.get('coords') is not None:
            st.markdown('#### Data quality summary')
            stats=st.session_state.stats
            cols_m=st.columns(5)
            for col,(lab,val) in zip(cols_m,[('Valid samples',stats['records']),('Excluded',stats['excluded']),('Mean',fmt(stats['mean'],5)),('Variance',fmt(stats['variance'],5)),('Dimension',st.session_state.mode)]):
                with col: metric_card(lab,str(val))
            if stats.get('geometry_warning'): st.warning(stats['geometry_warning'])
        with st.expander('Xem dữ liệu gốc'):
            st.dataframe(df.head(100),use_container_width=True,height=300)

with tabs[1]:
    st.markdown('<div class="section-head">Experimental variogram & model fitting</div><div class="section-sub">Một đồ thị isotropic lớn, các hướng riêng biệt và bảng so sánh mô hình được tách rõ để dễ đọc.</div>',unsafe_allow_html=True)
    coords=st.session_state.get('coords'); values=st.session_state.get('values')
    if coords is None: st.info('Hãy hoàn thành bước xác nhận dữ liệu ở tab 01 trước.')
    else:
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
        if st.button('TÍNH VARIOGRAM + AUTOFIT 5 MÔ HÌNH',type='primary',use_container_width=True):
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
                st.session_state.pop('manual_fit',None); st.session_state.pop('selected_model',None)
                st.session_state.update(iso=iso,directions=dirs,fits=fits,chosen_fit=fits[0],empirical=empirical,weight_mode=weight_mode,
                    lag_settings={'active_lag':active,'interval':interval,'min_pairs':int(min_pairs),'estimator':estimator,'weight_mode':weight_mode,'screen':screen,'sparse_ratio':sparse,'plateau_tolerance':plateau_tol,'vertical_scale':vertical_scale})
                st.session_state.pop('grid',None); st.session_state.pop('cv_df',None)
                st.success('Đã tính Variogram và tối ưu 5 mô hình.')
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
        method=st.selectbox('Interpolation method',['Ordinary Kriging','IDW'])
        nbh=st.slider('Number of neighbors',3,min(40,len(values)),min(12,len(values)))
        power=st.number_input('IDW power',0.5,5.0,2.0,0.25)
        radius_txt=st.text_input('Search radius (để trống = không giới hạn)','')
        radius=float(radius_txt) if radius_txt.strip() else None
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
            nx=st.slider('Grid NX',20,160,90,10); ny=st.slider('Grid NY',20,160,90,10)
            if st.button('RUN 2D KRIGING / IDW',type='primary'):
                with st.spinner('Đang nội suy lưới 2D...'):
                    try: st.session_state.grid=create_map(coords,values,fit,nx=nx,ny=ny,neighbors=nbh,method=method,power=power,max_radius=radius)
                    except Exception as exc: st.error(str(exc))
            if st.session_state.get('grid') is not None:
                xx,yy,pred,sd=st.session_state.grid
                f=go.Figure(go.Contour(x=xx[0,:],y=yy[:,0],z=pred,colorscale=PALETTE[palette_name],ncontours=35,connectgaps=False,colorbar=dict(title=st.session_state.var_name),contours=dict(showlines=True),line=dict(width=.35),hovertemplate='X=%{x:.4g}<br>Y=%{y:.4g}<br>Estimate=%{z:.5g}<extra></extra>'))
                f.add_trace(go.Scatter(x=coords[:,0],y=coords[:,1],mode='markers',name='Observed samples',marker=dict(size=6,color='white',line=dict(color='#172b4d',width=1))))
                f.update_layout(title=f'2D {method} · {st.session_state.var_name}',xaxis_title=st.session_state.coordinate_names[0],yaxis_title=st.session_state.coordinate_names[1],yaxis_scaleanchor='x',yaxis_scaleratio=1)
                st.plotly_chart(style_fig(f,620),use_container_width=True)
                if np.isfinite(sd).any():
                    u=go.Figure(go.Contour(x=xx[0,:],y=yy[:,0],z=sd,colorscale='Magma',ncontours=30,colorbar=dict(title='Estimation SD'),connectgaps=False))
                    u.add_trace(go.Scatter(x=coords[:,0],y=coords[:,1],mode='markers',marker=dict(size=5,color='white',line=dict(color='#172b4d',width=.8)),name='Samples'))
                    u.update_layout(title='Kriging estimation uncertainty',xaxis_title=st.session_state.coordinate_names[0],yaxis_title=st.session_state.coordinate_names[1],yaxis_scaleanchor='x',yaxis_scaleratio=1)
                    st.plotly_chart(style_fig(u,500),use_container_width=True)
                else: st.info('IDW không cung cấp kriging estimation SD.')
        else:
            nx=st.slider('Grid NX',4,35,14); ny=st.slider('Grid NY',4,35,14); nz=st.slider('Grid NZ',3,20,8)
            zscale=st.number_input('Vertical distance scale (Z)',0.01,100.0,float(st.session_state.get('lag_settings',{}).get('vertical_scale',1.0)),0.1)
            st.caption(f'Tổng số voxel: {nx*ny*nz:,}. Lưới lớn hơn cần nhiều tài nguyên máy chủ hơn.')
            if st.button('RUN XYZ 3D VOLUME',type='primary'):
                with st.spinner('Đang tính thể tích XYZ 3D...'):
                    try: st.session_state.grid=create_volume(coords,values,fit,nx=nx,ny=ny,nz=nz,neighbors=nbh,method=method,power=power,max_radius=radius,vertical_scale=zscale)
                    except Exception as exc: st.error(str(exc))
            if st.session_state.get('grid') is not None:
                xx,yy,zz,pred,sd=st.session_state.grid
                ii,jj,kk=(np.array(pred.shape)//2).astype(int)
                slice_defs=[('XY',xx[:,:,kk],yy[:,:,kk],pred[:,:,kk],xx[:,0,kk],yy[0,:,kk]),
                            ('XZ',xx[:,jj,:],zz[:,jj,:],pred[:,jj,:],xx[:,jj,0],zz[0,jj,:]),
                            ('YZ',yy[ii,:,:],zz[ii,:,:],pred[ii,:,:],yy[ii,:,0],zz[ii,0,:])]
                slice_cols=st.columns(3)
                for col,(title,xm,ym,zm,xaxis,yaxis) in zip(slice_cols,slice_defs):
                    with col:
                        sf=go.Figure(go.Contour(x=xaxis,y=yaxis,z=zm.T,colorscale=PALETTE[palette_name],ncontours=22,showscale=False,connectgaps=False))
                        sf.update_layout(title=f'{title} orthogonal section',xaxis_title=title[0],yaxis_title=title[1],margin=dict(l=35,r=8,t=45,b=35),height=330)
                        st.plotly_chart(style_fig(sf,330),use_container_width=True)
                xyz=np.column_stack([xx.ravel(),yy.ravel(),zz.ravel()]); vv=pred.ravel(); ok=np.isfinite(vv)
                if ok.sum()==0:
                    st.warning('Không có voxel hợp lệ trong vùng tìm kiếm. Hãy tăng bán kính hoặc số điểm lân cận.')
                elif ok.sum()>6000:
                    ids=np.linspace(0,ok.sum()-1,6000).astype(int); xyz=xyz[ok][ids]; vv=vv[ok][ids]
                else: xyz=xyz[ok]; vv=vv[ok]
                if len(vv):
                    iso3=go.Figure(go.Isosurface(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],value=vv,colorscale=PALETTE[palette_name],isomin=float(np.nanpercentile(vv,25)),isomax=float(np.nanpercentile(vv,90)),surface_count=5,caps=dict(x_show=False,y_show=False,z_show=False),opacity=.42,colorbar=dict(title=st.session_state.var_name)))
                    iso3.add_trace(go.Scatter3d(x=coords[:,0],y=coords[:,1],z=coords[:,2],mode='markers',name='Observed samples',marker=dict(size=3,color='#182b49')))
                    iso3.update_layout(title='XYZ 3D isosurface · observed samples',scene=dict(xaxis_title='X',yaxis_title='Y',zaxis_title='Z'),height=680,margin=dict(l=0,r=0,t=60,b=0),template='plotly_white')
                    st.plotly_chart(iso3,use_container_width=True)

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
                search_coords=coords.copy()
                search_target=np.asarray(target,dtype=float).copy()
                if coords.shape[1]==3:
                    search_coords[:,2]*=neighborhood_scale
                    search_target[2]*=neighborhood_scale
                tree=cKDTree(search_coords)
                dist,idx=tree.query(
                    search_target,k=min(max_neighbors,len(values)),
                    distance_upper_bound=radius
                )
                dist=np.atleast_1d(dist); idx=np.atleast_1d(idx)
                ok=np.isfinite(dist)&(idx<len(values))
                if ok.any():
                    tab=pd.DataFrame({
                        'Sample ID':idx[ok]+1,'Distance':dist[ok],
                        'Property':values[idx[ok]]
                    })
                    for j,nm in enumerate(names):
                        tab[nm]=coords[idx[ok],j]
                    st.session_state.neighborhood=tab.sort_values('Distance').reset_index(drop=True)
                    st.session_state.neighborhood_meta={
                        'target':np.asarray(target,dtype=float).tolist(),
                        'radius':float(radius),'vertical_scale':float(neighborhood_scale),
                        'max_neighbors':int(max_neighbors)
                    }
                else:
                    st.session_state.neighborhood=pd.DataFrame()
                    st.session_state.neighborhood_meta={
                        'target':np.asarray(target,dtype=float).tolist(),
                        'radius':float(radius),'vertical_scale':float(neighborhood_scale),
                        'max_neighbors':int(max_neighbors)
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
                    coords,values,meta['target'],tab,meta['radius'],st.session_state.var_name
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
    st.markdown('<div class="section-head">Cross-validation & export center</div><div class="section-sub">Leave-one-out validation và gói kết quả có thể tải về để lưu trữ hoặc đưa vào báo cáo.</div>',unsafe_allow_html=True)
    coords=st.session_state.get('coords'); values=st.session_state.get('values'); fit=st.session_state.get('chosen_fit')
    if coords is None or fit is None: st.info('Cần chạy Variogram & AutoFit trước.')
    else:
        neighbors=st.slider('CV neighbors',3,min(40,len(values)),min(12,len(values)),key='cv_nbh')
        cv_method=st.selectbox('CV method',['Ordinary Kriging','IDW'],key='cv_method')
        if st.button('RUN LEAVE-ONE-OUT CROSS-VALIDATION',type='primary',use_container_width=True):
            with st.spinner('Đang chạy LOOCV...'):
                try:
                    cv,metrics=leave_one_out(coords,values,fit,neighbors=neighbors,method=cv_method,vertical_scale=st.session_state.get('lag_settings',{}).get('vertical_scale',1.0))
                    st.session_state.cv_df=cv; st.session_state.cv_metrics=metrics
                except Exception as exc: st.error(str(exc))
        if st.session_state.get('cv_metrics'):
            met=st.session_state.cv_metrics
            cols=st.columns(5)
            for col,(lab,val) in zip(cols,[('N',met['n']),('ME',fmt(met['ME'],5)),('MAE',fmt(met['MAE'],5)),('RMSE',fmt(met['RMSE'],5)),('Predictive R²',fmt(met['R2_predict'],5))]):
                with col: metric_card(lab,str(val))
            cv=st.session_state.cv_df
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=cv.observed,y=cv.predicted,mode='markers',marker=dict(size=8,color='#0e9f9a',line=dict(color='white',width=1)),name='LOOCV samples'))
            lo=float(np.nanmin([cv.observed.min(),cv.predicted.min()])); hi=float(np.nanmax([cv.observed.max(),cv.predicted.max()]))
            fig.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode='lines',line=dict(color='#e39a2b',dash='dash'),name='1:1 reference'))
            fig.update_layout(title='Cross-validation · predicted vs observed',xaxis_title='Observed',yaxis_title='Predicted')
            st.plotly_chart(style_fig(fig,460),use_container_width=True)
            with st.expander('LOOCV records'): st.dataframe(cv,use_container_width=True)
        st.markdown('#### Download analysis package')
        if st.button('BUILD RESULT PACKAGE',type='primary'):
            try:
                st.session_state.analysis_summary={'dataset':st.session_state.get('dataset_title'),'variable':st.session_state.get('var_name'),'mode':st.session_state.get('mode'),'statistics':st.session_state.get('stats'),'lag_settings':st.session_state.get('lag_settings'),'selected_model':fit.dictionary(),'cross_validation':st.session_state.get('cv_metrics'),'notes':'Independent V4.1 engine. Confirm coordinate assignments and geostatistical assumptions before interpreting.'}
                st.session_state.export_bytes=build_export_zip()
                st.success('Đã đóng gói kết quả.')
            except Exception as exc: st.error(str(exc))
        if st.session_state.get('export_bytes'):
            st.download_button('⬇ DOWNLOAD VARIOGRAM RESULTS (.ZIP)',data=st.session_state.export_bytes,file_name='VARIOGRAM_LAB_WEB_RESULTS.zip',mime='application/zip',use_container_width=True)

st.markdown('<div style="margin-top:24px;padding:12px 2px;border-top:1px solid #e1e8f0;color:#7b8798;font-size:11px">VARIOGRAM LAB WEB · Independent geostatistics implementation · Always validate coordinate mapping, variogram assumptions and cross-validation before using results in engineering decisions.</div>',unsafe_allow_html=True)
