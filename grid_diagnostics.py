"""Grid-resolution diagnostics: geometry, common-domain comparison and timing."""
from time import perf_counter
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.interpolate import RegularGridInterpolator


def counts_from_spacing(spans, requested, bounds):
    spans, requested = np.asarray(spans, float), np.asarray(requested, float)
    if not np.isfinite(requested).all() or np.any(requested <= 0):
        raise ValueError('Bước lưới phải hữu hạn và lớn hơn 0.')
    raw = np.ceil(spans / requested) + 1
    shape = tuple(int(np.clip(n, lo, hi)) for n, (lo, hi) in zip(raw, bounds))
    return shape, bool(any(n > hi or n < lo for n, (lo, hi) in zip(raw, bounds)))


def domain(coords, margin=0):
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    pad = margin * np.maximum(hi-lo, 1e-9)
    return lo-pad, hi+pad


def well_groups(coords, dataset, axes):
    """Match prepared sample coordinates to unambiguous well IDs, if available."""
    if dataset is None or not hasattr(dataset, 'frame'):
        return None
    frame = dataset.frame
    name = next((c for c in frame if str(c).lower().strip() in
                 ('well','well_id','wellid','well name','well_name','giếng')), None)
    if name is None or not all(a in frame for a in axes) or name in axes:
        return None
    table = frame[list(axes)+[name]].copy()
    for a in axes:
        table[a] = pd.to_numeric(table[a], errors='coerce')
    table = table.dropna().drop_duplicates()
    if table.duplicated(list(axes)).any():
        return None
    joined = pd.DataFrame(coords, columns=axes).merge(table, on=list(axes), how='left', sort=False)
    return joined[name].astype(str).to_numpy() if joined[name].notna().all() else None


def grid_figure(coords, axes, shape, margin=0, groups=None, down=False):
    lo, hi = domain(coords, margin)
    lines = [np.linspace(a,b,n) for a,b,n in zip(lo,hi,shape)]
    fig = go.Figure()
    dim = len(shape)
    segments = [[] for _ in shape]
    def add(p, q):
        for i in range(dim):
            segments[i].extend([p[i], q[i], None])
    # Draw grid lines on all six outer faces; no rendering-only subdivision.
    for i in range(dim):
        for j in range(dim):
            if i == j:
                continue
            other = [k for k in range(dim) if k not in (i,j)]
            for level in lines[j]:
                for side in ([lo[other[0]], hi[other[0]]] if other else [0]):
                    p, q = lo.copy(), lo.copy()
                    p[j] = q[j] = level
                    q[i] = hi[i]
                    if other:
                        p[other[0]] = q[other[0]] = side
                    add(p, q)
    line = dict(color='#8ca2bd', width=1)
    marker = dict(size=3 if dim == 3 else 6, color='#dc6b22')
    if dim == 3:
        fig.add_scatter3d(x=segments[0], y=segments[1], z=segments[2], mode='lines',
                          name='Mặt ngoài lưới', line=line, hoverinfo='skip')
        if groups is not None:
            # Only actual observed samples, never fabricated trajectories.
            for group in np.unique(groups):
                pts = coords[groups == group]
                fig.add_scatter3d(x=pts[:,0], y=pts[:,1], z=pts[:,2], mode='markers',
                                  name=str(group), marker=dict(size=3))
        else:
            fig.add_scatter3d(x=coords[:,0], y=coords[:,1], z=coords[:,2],
                              mode='markers', name='Vị trí mẫu đo (chưa có mã giếng)', marker=marker)
        fig.update_layout(scene=dict(xaxis_title=axes[0], yaxis_title=axes[1],
                                     zaxis_title=axes[2], aspectmode='auto',
                                     zaxis=dict(autorange='reversed' if down else True)))
    else:
        fig.add_scatter(x=segments[0], y=segments[1], mode='lines', line=line,
                        name='Lưới', hoverinfo='skip')
        fig.add_scatter(x=coords[:,0], y=coords[:,1], mode='markers', marker=marker,
                        name='Vị trí mẫu', text=groups)
        fig.update_layout(xaxis_title=axes[0], yaxis_title=axes[1], yaxis_scaleanchor='x')
    fig.update_layout(height=530, margin=dict(l=10,r=10,t=25,b=10))
    return fig


def scaled_shape(base, bounds, factor, cap):
    shape = [int(np.clip(1+round((n-1)*factor),lo,hi))
             for n,(lo,hi) in zip(base,bounds)]
    while np.prod(shape) > cap:
        options = [i for i,n in enumerate(shape) if n > bounds[i][0]]
        if not options:
            raise ValueError('Giới hạn nút nhỏ hơn lưới tối thiểu.')
        i = max(options, key=lambda j: shape[j]/max(1,bounds[j][0]))
        shape[i] -= 1
    return tuple(shape)


def sensitivity(run, levels, names, lo, hi):
    """Compare fields resampled onto identical probe coordinates, no refitting."""
    dim = len(lo)
    probe_axes = [np.linspace(a,b,21 if dim==2 else 15) for a,b in zip(lo,hi)]
    probes = np.column_stack([x.ravel() for x in np.meshgrid(*probe_axes,indexing='ij')])
    computed = []
    for shape in levels:
        t0 = perf_counter()
        targets, estimates = run(shape)
        seconds = perf_counter()-t0
        axes = [np.unique(targets[:,i]) for i in range(dim)]
        order = np.lexsort(tuple(targets[:,i] for i in reversed(range(dim))))
        field = np.asarray(estimates).reshape(len(targets),len(names))
        sampled = RegularGridInterpolator(axes,field[order].reshape(tuple(map(len,axes))+(len(names),)),
                                          bounds_error=False,fill_value=np.nan)(probes)
        computed.append((shape,seconds,field,sampled))
    ref = computed[-1][3]
    common = np.logical_and.reduce([np.isfinite(item[3]) for item in computed])
    rows = []
    for shape,seconds,field,sampled in computed:
        for j,name in enumerate(names):
            valid = common[:,j]
            delta = sampled[valid,j]-ref[valid,j]
            f = field[:,j]
            rows.append(dict(level=' × '.join(map(str,shape)), property=name, nodes=int(np.prod(shape)),
                             cells=int(np.prod(np.asarray(shape)-1)),
                             **{f'd{a}':float(d) for a,d in zip('XYZ',(hi-lo)/(np.asarray(shape)-1))},
                             seconds=seconds, valid_nodes=int(np.isfinite(f).sum()),
                             common_probes=int(valid.sum()), total_probes=len(probes),
                             mean_common=float(np.mean(sampled[valid,j])) if valid.any() else np.nan,
                             rmse_vs_fine=float(np.sqrt(np.mean(delta**2))) if valid.any() else np.nan,
                             mae_vs_fine=float(np.mean(abs(delta))) if valid.any() else np.nan,
                             max_abs_vs_fine=float(np.max(abs(delta))) if valid.any() else np.nan))
    return pd.DataFrame(rows)


def sensitivity_panel(run, coords, axes, base, bounds, names, key, signature, margin=0, cap=25000):
    with st.expander('Phân tích độ nhạy mật độ lưới & thời gian tính'):
        st.caption('Giữ nguyên dữ liệu, variogram, lân cận và phương pháp. So sánh trường nội suy '
                   'trên cùng các điểm kiểm tra bằng nội suy tuyến tính đa chiều; chỉ dùng điểm có '
                   'giá trị hữu hạn ở mọi mức. Lưới mịn nhất là tham chiếu số, không phải dữ liệu thật.')
        levels = sorted(set(scaled_shape(base,bounds,f,cap) for f in (.5,1.,1.5)),key=np.prod)
        st.write('Các mức dự kiến: ' + ' → '.join(' × '.join(map(str,n)) for n in levels))
        if len(levels) < 2:
            st.info('Cần ít nhất hai mức lưới khác nhau. Thay đổi lưới cơ sở.')
            return
        token = (signature,tuple(levels))
        if st.session_state.get(key+'_token') != token:
            st.session_state.pop(key+'_result',None)
            st.session_state[key+'_token'] = token
        if st.button('Chạy khảo sát độ nhạy',key=key+'_run'):
            st.session_state.pop(key+'_result',None)
            try:
                with st.spinner('Đang tính từng mức lưới (không dùng cache kết quả)…'):
                    st.session_state[key+'_result'] = sensitivity(run,levels,names,*domain(coords,margin))
            except Exception as exc:
                st.error(str(exc))
        table = st.session_state.get(key+'_result')
        if table is None:
            return
        st.dataframe(table,hide_index=True)
        if (table.common_probes == 0).any():
            st.warning('Không có điểm chung hợp lệ cho ít nhất một thuộc tính; không thể kết luận độ nhạy.')
        elif (table.common_probes / table.total_probes < .5).any():
            st.warning('Dưới 50% điểm kiểm tra chung có giá trị; diễn giải chỉ trên phần miền được hỗ trợ.')
        timing = table.drop_duplicates('level').set_index('nodes')['seconds']
        st.write('Thời gian nội suy (giây) theo tổng số nút')
        st.line_chart(timing)
        st.write('RMSE chênh lệch so với lưới mịn nhất (đơn vị thuộc tính)')
        st.line_chart(table.pivot(index='nodes',columns='property',values='rmse_vs_fine'))
        st.caption('Thời gian đo bằng đồng hồ thực, không tính fit variogram, vẽ hình hoặc xuất tệp. '
                   'RMSE này không phải RMSE kiểm định chéo. Lưới mịn hơn không mặc nhiên chính xác hơn.')
        st.download_button('Tải CSV khảo sát độ nhạy',table.to_csv(index=False).encode('utf-8-sig'),
                           file_name=key+'_sensitivity.csv',mime='text/csv',key=key+'_download')
