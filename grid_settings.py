"""Grid geometry and Streamlit controls shared by map and volume interpolation."""
import numpy as np
from scipy.spatial import cKDTree
import streamlit as st
from grid_diagnostics import counts_from_spacing, grid_figure


def suggest_grid(coords, bounds, spans, groups=None):
    """Use half the median horizontal nearest-site distance and observed vertical sampling."""
    xy = coords[:, :2]
    depth_steps = []
    if groups is not None:
        sites = []
        for group in np.unique(groups):
            samples = coords[groups == group]
            sites.append(np.median(samples[:,:2], axis=0))
            if coords.shape[1] == 3:
                depth_steps.extend(np.diff(np.unique(samples[:,2])))
        xy = np.asarray(sites)
    sites = np.unique(xy, axis=0)
    if len(sites) > 1:
        distances = cKDTree(sites).query(sites, k=2)[0][:,1]
        horizontal = np.median(distances) / 2
    else:
        horizontal = max(max(spans[:2]), 1.)
    steps = [horizontal, horizontal]
    if coords.shape[1] == 3:
        levels = np.unique(coords[:,2])
        if not depth_steps and 1 < len(levels) < len(coords):
            depth_steps = np.diff(levels).tolist()
        vertical = np.median(depth_steps) if depth_steps else spans[2]/max(1, np.cbrt(len(coords))-1)
        steps.append(vertical)
    shape = tuple(int(np.clip(1+np.ceil(span/step) if step > 0 else low, low, high))
                  for span,step,(low,high) in zip(spans,steps,bounds))
    return shape


def grid_controls(coords, axes, bounds, defaults, key, margin=0., groups=None):
    spans = np.ptp(coords, axis=0)
    # The existing XY map includes a 5% border on both ends of each axis.
    spans = spans + 2*margin*np.maximum(spans,1e-9)
    mode = st.radio('Chế độ chia lưới', ['Thủ công','Tự động','Theo kích thước ô Δ'], horizontal=True, key=f'{key}_mode')
    if mode == 'Tự động':
        shape = suggest_grid(coords,bounds,spans,groups)
        st.caption('X, Y dùng nửa khoảng cách trung vị tới giếng gần nhất (tâm giếng theo mã nhóm), '
                   'hoặc tới vị trí XY gần nhất khi thiếu mã giếng. Z dùng bước lấy mẫu đứng trung vị; '
                   'với dữ liệu rải rác thiếu thông tin lớp, số khoảng đứng xấp xỉ căn bậc ba của số mẫu trừ 1. '
                   'Số nút trên từng trục được giới hạn trong khoảng ' +
                   ', '.join(f'{a}: {lo}–{hi}' for a,(lo,hi) in zip('XYZ',bounds)) + '.')
    elif mode == 'Theo kích thước ô Δ':
        requested = tuple(float(col.number_input(f'Δ{axis} mong muốn', min_value=1e-12,
                            value=max(float(span)/(default-1),1e-12), format='%.8g',
                            key=f'{key}_spacing_{axis}'))
                          for col,axis,span,default in zip(st.columns(len(axes)), 'XYZ', spans, defaults))
        shape, clipped = counts_from_spacing(spans,requested,bounds)
        if clipped:
            st.warning('Kích thước yêu cầu vượt giới hạn số nút; xem bước lưới thực tế bên dưới.')
        st.caption('Giữ nguyên biên miền: N = ceil(L / Δ yêu cầu) + 1; Δ thực tế = L / (N−1).')
    else:
        shape = tuple(int(col.number_input(f'N{axis} · số nút', min_value=low, max_value=high,
                                           value=default, step=1, key=f'{key}_{axis}'))
                      for col,axis,(low,high),default in zip(st.columns(len(axes)), 'XYZ', bounds, defaults))
    spacing = spans / (np.asarray(shape)-1)
    st.write(' × '.join(map(str, shape)) + f' = {int(np.prod(shape)):,} nút · '
             + f'{int(np.prod(np.asarray(shape)-1)):,} ô hình học')
    st.caption('Bước lưới theo đơn vị tọa độ gốc · ' +
               ' · '.join(f'Δ{a} = {d:,.3f} ({name})' for a,d,name in zip('XYZ',spacing,axes)))
    if st.checkbox('Hiển thị lưới và vị trí mẫu / giếng',key=f'{key}_preview'):
        down = len(axes)==3 and st.checkbox('Z dương hướng xuống',value='depth' in str(axes[-1]).lower(),
                                            key=f'{key}_preview_down')
        st.plotly_chart(grid_figure(coords,axes,shape,margin,groups,down),
                        use_container_width=True,key=f'{key}_figure')
        st.caption('Hình hiển thị các đường lưới trên mặt ngoài và vị trí đo thực; không dựng quỹ đạo giếng giả.')
    return mode, shape, spacing
