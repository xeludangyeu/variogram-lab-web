"""Streamlit's bivariate variography and cokriging workspace."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.spatial import QhullError

from cokriging import CURVES, fit, grid, holdout, prepare
from variogram_core import _metric_coords, read_data
from grid_settings import grid_controls
from grid_diagnostics import sensitivity_panel
from distribution_qc import RAW, NORMALIZERS, ADAPTIVE, transform_property, preview


@st.cache_data(max_entries=8, show_spinner=False)
def analyze(coords, values, z_scale, cutoff, bins, n_grid, neighbors):
    metric = _metric_coords(coords, z_scale)
    model, lags = fit(metric, values, cutoff, bins)
    return model, lags, grid(coords, values, model, z_scale, n_grid, neighbors)


def variograms(model, table, names, cutoff):
    titles = [names[0], names[1], f'{names[0]} × {names[1]}']
    for col, (k, (a,b)) in zip(st.columns(3), enumerate(CURVES)):
        d = table.loc[table.curve == k]
        h = np.linspace(cutoff / 1000, cutoff, 200)
        g = (model.nugget[a,b] + model.sill[a,b] * (-np.expm1(np.log(.05)*h/model.range95)))
        fig = go.Figure(go.Scatter(x=np.r_[0,h], y=np.r_[0,g * model.scale[a]*model.scale[b]],
                                   mode='lines', name='LMC', line=dict(color='#285bb4')))
        for label, mask, symbol in [('Thực nghiệm', d.pairs >= 3, 'circle'), ('Ít hơn 3 cặp', d.pairs < 3, 'circle-open')]:
            fig.add_scatter(x=d.distance[mask], y=d.gamma[mask], customdata=d.pairs[mask],
                            mode='markers', name=label, marker=dict(symbol=symbol, color='#c46d19'),
                            hovertemplate='h=%{x:.3g}<br>γ=%{y:.4g}<br>%{customdata} cặp<extra></extra>')
        fig.update_layout(title=titles[k], xaxis_title='Khoảng cách hiệu dụng h',
                          yaxis_title='γ(h)' if a == b else 'γ₁₂(h)', height=350,
                          margin=dict(l=15,r=10,t=55,b=20), legend=dict(orientation='h'))
        col.plotly_chart(fig, use_container_width=True)


def spatial_plot(coords, values, targets, field, axes, name, colorscale, positive_down, measured):
    fig = go.Figure()
    coord = coords if measured else targets
    field = values if measured else field
    valid = np.isfinite(field)
    scale = dict(colorscale=colorscale, colorbar=dict(title=name))
    if len(axes) == 2:
        if measured:
            fig.add_scatter(x=coord[valid,0], y=coord[valid,1], mode='markers',
                            marker=dict(size=6,color=field[valid], **scale))
        else:
            shape = tuple(len(np.unique(c)) for c in targets.T)
            fig.add_heatmap(x=np.unique(targets[:,0]), y=np.unique(targets[:,1]),
                            z=field.reshape(shape).T, hoverongaps=False, **scale)
        fig.update_layout(xaxis_title=axes[0], yaxis_title=axes[1], yaxis_scaleanchor='x')
    else:
        if measured:
            fig.add_scatter3d(x=coord[valid,0], y=coord[valid,1], z=coord[valid,2], mode='markers',
                              marker=dict(size=3.5, color=field[valid], **scale))
        else:
            shape = tuple(len(np.unique(c)) for c in targets.T)
            cube = field.reshape(shape)
            layers = st.slider('Lớp Z (1 = Z nhỏ nhất)', 1, shape[2], (shape[2]+1)//2, key='ck_slice')
            slices = [(shape[0]//2, slice(None), slice(None)),
                      (slice(None), shape[1]//2, slice(None)), (slice(None), slice(None), layers-1)]
            for i, cut in enumerate(slices):
                xyz = [c.reshape(shape)[cut] for c in targets.T]
                color = cube[cut]
                # Mask geometry too, so unsupported cells cannot be drawn through holes.
                fig.add_surface(x=xyz[0], y=xyz[1], z=np.where(np.isfinite(color), xyz[2], np.nan),
                                surfacecolor=color, cmin=np.nanmin(field), cmax=np.nanmax(field),
                                showscale=i == 0, connectgaps=False, **scale,
                                hovertemplate='X=%{x:.5g}<br>Y=%{y:.5g}<br>Z=%{z:.5g}<br>Giá trị=%{surfacecolor:.5g}<extra></extra>')
        fig.update_layout(scene=dict(xaxis_title=axes[0], yaxis_title=axes[1], zaxis_title=axes[2],
                                     zaxis=dict(autorange='reversed' if positive_down else True),
                                     aspectmode='auto'))
    fig.update_layout(title=name, height=540, margin=dict(l=10,r=10,t=55,b=10))
    return fig


def static_xyz(figure, axes, title, colorscale, positive_down):
    """Render the same observations or selected three sections without WebGL."""
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure

    cmap = colormaps['terrain' if colorscale == 'Earth' else colorscale.lower()]
    image = Figure(figsize=(8, 5.5), layout='constrained')
    ax = image.add_subplot(projection='3d')
    first = figure.data[0]
    if first.type == 'scatter3d':
        colors = np.asarray(first.marker.color)
        mappable = ax.scatter(first.x, first.y, first.z, c=colors, cmap=cmap,
                              s=11, depthshade=False)
    else:
        norm = Normalize(first.cmin, first.cmax)
        mappable = ScalarMappable(norm=norm, cmap=cmap)
        for plane in figure.data:
            xyz = [np.asarray(c) for c in (plane.x, plane.y, plane.z)]
            field = np.asarray(plane.surfacecolor)
            # Color a face by its four nodes and omit cells extending beyond the hull.
            cells = (field[:-1,:-1] + field[1:,:-1] + field[:-1,1:] + field[1:,1:]) / 4
            rgba = cmap(norm(cells))
            rgba[~np.isfinite(cells), 3] = 0
            ax.plot_surface(*xyz, facecolors=rgba, rstride=1, cstride=1,
                            shade=False, linewidth=0, antialiased=False)
    ax.set(xlabel=axes[0], ylabel=axes[1], zlabel=axes[2], title=title)
    if positive_down:
        ax.invert_zaxis()
    image.colorbar(mappable, ax=ax, shrink=.7, pad=.1)
    png = io.BytesIO()
    image.savefig(png, format='png', dpi=140)
    return png.getvalue()


def result_zip(axes, names, params, model, table, targets, est, var, cv):
    output = io.BytesIO()
    frame = pd.DataFrame(targets, columns=axes)
    for i, name in enumerate(names):
        frame[f'estimate_{name}'] = est[:,i]
        frame[f'variance_{name}'] = var[:,i]
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('grid.csv', frame.to_csv(index=False))
        z.writestr('variograms.csv', table.assign(curve=table.curve.map(
            {0:names[0], 1:names[1], 2:'cross'})).to_csv(index=False))
        units = np.outer(model.scale, model.scale)
        params = dict(params, axes=axes, properties=names, model='exponential LMC',
                      range95=model.range95, nugget=(model.nugget*units).tolist(),
                      partial_sill=(model.sill*units).tolist())
        if cv is not None:
            summary, ids = cv
            z.writestr('validation.csv', summary.to_csv(index=False))
            params['holdout_ids'] = ids.tolist()
        z.writestr('model.json', json.dumps(params, ensure_ascii=False, indent=2))
    return output.getvalue()


def render(ds, axes, primary, missing, colorscale):
    st.subheader('Co-kriging · Hai thuộc tính')
    st.write('Chọn hai thuộc tính trên cùng hệ tọa độ để xem variogram riêng, variogram chéo và ước lượng cho từng thuộc tính.')
    if ds is None:
        st.info('Đang dùng bộ dữ liệu tổng hợp gồm 750 mẫu tại 30 giếng. Bạn cũng có thể tải dữ liệu riêng ở thanh bên.')
        example = Path(__file__).parent / 'examples' / 'Variogram_3D_750_samples.csv'
        ds = read_data(str(example))
        axes = ['X_m', 'Y_m', 'TVDSS_m']
        primary = 'Porosity_pct'
        st.download_button('Tải CSV mẫu 30 giếng', example.read_bytes(), file_name=example.name, mime='text/csv')
    if len(axes) < 2:
        st.info('Chọn 2D · XY hoặc 3D · XYZ và gán tọa độ ở tab 01.')
        return
    df = ds.frame
    props = [c for c in df.columns if c not in axes and pd.to_numeric(df[c], errors='coerce').notna().any()]
    if len(set(axes)) != len(axes) or len(props) < 2:
        st.info('Cần các cột tọa độ riêng và ít nhất hai cột thuộc tính dạng số.')
        return
    st.caption(f'{ds.title}  ·  Tọa độ: {" / ".join(axes)}  ·  Đơn vị các trục tọa độ phải thống nhất.')
    c1,c2 = st.columns(2)
    a = c1.selectbox('Thuộc tính thứ nhất', props, index=props.index(primary) if primary in props else 0)
    others = [c for c in props if c != a]
    idx = next((i for i,c in enumerate(others) if any(s in str(c).lower() for s in ('perm','thấm'))), 0)
    b = c2.selectbox('Thuộc tính thứ hai', others, index=idx)
    log_b = st.checkbox(f'Dùng log10 cho {b}', key='ck_log',
                        help='Kết quả, phương sai và sai số của thuộc tính thứ hai sẽ ở thang log10.')
    names = [a, b]
    rest = [c for c in df.columns if c not in axes+[a,b]]
    group_default = next((i+1 for i,c in enumerate(rest) if str(c).lower() in ('well','well_id','wellid','giếng')), 0)
    group = st.selectbox('Giữ nguyên nhóm khi kiểm định', [None]+rest, index=group_default,
                         format_func=lambda c: 'Theo từng vị trí mẫu' if c is None else str(c))
    try:
        coords, raw_values, groups, merged = prepare(df, axes, [a,b], missing, False, group)
    except ValueError as exc:
        st.warning(str(exc))
        return
    t1,t2=st.columns(2)
    mode_a=t1.selectbox('Biến đổi thuộc tính thứ nhất',NORMALIZERS,key='ck_transform_a')
    mode_b=t2.selectbox('Biến đổi thuộc tính thứ hai',NORMALIZERS,key='ck_transform_b',disabled=log_b)
    if log_b: mode_b='log10'
    modes=(mode_a,mode_b)
    values=raw_values.copy()
    metadata=[]
    try:
        for j,mode in enumerate(modes):
            values[:,j],meta=transform_property(raw_values[:,j],mode)
            metadata.append(meta)
    except (ValueError,RuntimeError,OverflowError,FloatingPointError) as exc:
        st.session_state.pop('ck_result',None)
        st.session_state.pop('ck_cv',None)
        st.warning(str(exc))
        return
    names=[name if mode==RAW else f'{mode}({name})' for name,mode in zip([a,b],modes)]
    if st.checkbox('QC phân phối trước / sau cho hai thuộc tính',key='ck_distribution_preview'):
        for j,name in enumerate([a,b]):
            st.markdown('##### '+str(name))
            preview(raw_values[:,j],values[:,j],modes[j],f'ck_qc_{j}')
            if 'lambda' in metadata[j]: st.write('λ:',metadata[j]['lambda'])
    st.caption('Biến đổi sau khi gộp vị trí trùng; variogram, cross-variogram, nội suy và sai số nằm trên thang đã chọn.')
    if any(mode in ADAPTIVE for mode in modes):
        st.warning('Kiểm định hiện tại dùng phép biến đổi fit toàn bộ mẫu; kết quả chỉ có điều kiện trên biến đổi, chưa kiểm định độc lập toàn quy trình.')
    counts = np.isfinite(values).sum(axis=0)
    st.caption(f'{counts[0]} vị trí có {a} · {counts[1]} vị trí có {b} · '
               f'{np.isfinite(values).all(axis=1).sum()} vị trí có cả hai · {merged} dòng trùng đã gộp theo trung bình.')
    with st.expander('Khoảng cách, lưới và lân cận'):
        z_scale = st.number_input('Hệ số khoảng cách theo Z', min_value=.001, max_value=1000., value=1.,
                                  disabled=len(axes)==2, help='Nhân ΔZ trước khi tính khoảng cách. Ví dụ 5 khi range ngang gấp 5 lần range đứng.') if len(axes)==3 else 1.
        extent = np.linalg.norm(np.ptp(_metric_coords(coords, z_scale),axis=0))
        cutoff = st.number_input('Lag tối đa (đơn vị khoảng cách hiệu dụng)', min_value=1e-8,
                                 value=float(extent/2), format='%.5g')
        bins = st.slider('Số lớp lag', 5, 30, 12)
        neighbors = st.slider('Lân cận gần nhất cho mỗi thuộc tính', 3, 30, 12)
    grid_mode, n_grid, spacing = grid_controls(coords, axes, [(3,32)]*len(axes), [12]*len(axes),
                                              f'ck_grid_{len(axes)}', groups=groups)
    signature = (tuple(axes), tuple(names), group, z_scale, cutoff, bins, n_grid, neighbors,
                 hashlib.sha256(coords.tobytes()+values.tobytes()).hexdigest(),
                 None if groups is None else hashlib.sha256(pd.util.hash_array(groups).tobytes()).hexdigest())
    if st.session_state.get('ck_signature') != signature:
        st.session_state.pop('ck_result', None)
        st.session_state.pop('ck_cv', None)
        st.session_state.ck_signature = signature
    if st.button('Tính variogram và co-kriging', type='primary'):
        try:
            with st.spinner('Đang khớp ba variogram và giải hệ co-kriging…'):
                st.session_state.ck_result = analyze(coords, values, z_scale, cutoff, bins, n_grid, neighbors)
        except (ValueError, np.linalg.LinAlgError, QhullError) as exc:
            st.error(str(exc))
    result = st.session_state.get('ck_result')
    if result is None:
        return
    model, table, (targets, est, var) = result
    def run_grid_level(shape):
        points, predictions, _ = grid(coords,values,model,z_scale,shape,neighbors)
        return points, predictions
    sensitivity_panel(run_grid_level,coords,axes,n_grid,[(3,32)]*len(axes),names,
                      f'ck_sensitivity_{len(axes)}',signature,cap=32768 if len(axes)==3 else 1024)
    supported = int(np.isfinite(est[:,0]).sum())
    st.caption(f'{supported:,} / {len(targets):,} nút nằm trong bao lồi và có kết quả nội suy.')
    variograms(model, table, names, cutoff)
    st.caption('Điểm là semivariance theo lớp lag. Đường là mô hình đồng vùng hóa tuyến tính (LMC). '
               'Variogram chéo giữ nguyên dấu. Di chuột để xem số cặp.')
    with st.expander('Thông số LMC và bảng cặp mẫu'):
        st.write(f'Mô hình mũ · range thực dụng 95% = {model.range95:,.4g} đơn vị khoảng cách hiệu dụng.')
        if model.range95 > cutoff:
            st.warning('Range khớp vượt lag tối đa. Dữ liệu trong khoảng khảo sát chưa xác định rõ sill.')
        units = np.outer(model.scale, model.scale)
        for title, mat in [('Nugget',model.nugget), ('Partial sill',model.sill)]:
            st.write(title)
            st.dataframe(pd.DataFrame(mat*units,index=names,columns=names))
        st.dataframe(table.assign(curve=table.curve.map({0:names[0],1:names[1],2:'Chéo'})))
    c1,c2 = st.columns(2)
    attr = c1.radio('Thuộc tính hiển thị', names, horizontal=True)
    idx = names.index(attr)
    view = c2.radio('Trường hiển thị', ['Ước lượng','Độ lệch chuẩn','Mẫu đo'], horizontal=True)
    down = len(axes)==3 and st.checkbox('Chiều dương của Z hướng xuống',
                      value=any(s in axes[-1].lower() for s in ['depth','tvd']) and 'tvdss' not in axes[-1].lower())
    field = np.sqrt(var[:,idx]) if view=='Độ lệch chuẩn' else est[:,idx]
    fig = spatial_plot(coords, values[:,idx], targets, field, axes, f'{view} · {attr}', colorscale,
                       down, view=='Mẫu đo')
    if len(axes) == 3 and st.checkbox('Xem ảnh 3D tĩnh (PNG, dùng khi máy thiếu WebGL)', key='ck_png'):
        png = static_xyz(fig, axes, f'{view} · {attr}', colorscale, down)
        st.image(png, caption=f'{view} · {attr}')
        st.download_button('Tải ảnh 3D PNG', png, file_name='co_kriging_3D.png', mime='image/png')
    else:
        st.plotly_chart(fig, use_container_width=True)
    st.caption('Lưới chỉ hiển thị trong bao lồi của tập vị trí mẫu. Độ lệch chuẩn là căn phương sai co-kriging theo LMC đã khớp.')
    if st.button('Kiểm định trên 20% giếng / vị trí giữ lại', key='ck_validate'):
        try:
            with st.spinner('Đang khớp lại LMC bằng tập huấn luyện…'):
                cv, ids = holdout(_metric_coords(coords,z_scale), values, groups, cutoff, bins, neighbors)
                st.session_state.ck_cv = (cv.assign(property=cv.property.map(dict(enumerate(names)))), ids)
        except (ValueError, np.linalg.LinAlgError) as exc:
            st.warning(str(exc))
    cv = st.session_state.get('ck_cv')
    if cv is not None:
        st.caption(f'Giữ lại {len(cv[1])} {"giếng/nhóm" if group else "vị trí"}, ẩn cả hai thuộc tính. '
                   'OK dùng cùng lân cận và variogram biên của LMC huấn luyện. ME = dự báo − quan sát.')
        st.dataframe(cv[0], hide_index=True)
        if group:
            st.write('Giếng/nhóm kiểm tra: ' + ', '.join(map(str, cv[1])))
    params = dict(vertical_scale=z_scale, cutoff=cutoff, bins=bins, neighbors=neighbors,
                  grid_resolution=dict(zip(axes,n_grid)), grid_mode=grid_mode,
                  grid_spacing=dict(zip(axes,spacing.tolist())), grid_nodes=len(targets),
                  grid_cells=int(np.prod(np.asarray(n_grid)-1)), grid_nodes_inside_hull=supported, group=group, log10_second=log_b, lag_min_pairs=3, transformations=metadata, estimate_scale='transformed; no back-transform')
    st.download_button('Tải variogram, mô hình, lưới và kết quả kiểm định', result_zip(
        axes, names, params, model, table, targets, est, var, cv), file_name='cokriging_results.zip')
