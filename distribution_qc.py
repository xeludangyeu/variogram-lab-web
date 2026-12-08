"""Distribution QC and reproducible property transformations."""
import numpy as np
import pandas as pd
from scipy import stats
import plotly.graph_objects as go
import streamlit as st

RAW = 'Gốc (không biến đổi)'
NORMALIZERS = [RAW,'log10','ln','log1p','sqrt','Cube root','Box-Cox','Yeo-Johnson',
               'asinh','Logit (0–1)','Logit (0–100%)','Normal score (rankit)']
METHODS = NORMALIZERS + ['Z-score (standardization)','Rank / (N+1)','Median indicator (Z >= median)']
ADAPTIVE = {'Box-Cox','Yeo-Johnson','Normal score (rankit)','Z-score (standardization)',
            'Rank / (N+1)','Median indicator (Z >= median)'}


def transform_property(values, method):
    """Fit on finite observations only; preserve missing values and sample order."""
    v = np.asarray(values,float)
    valid = np.isfinite(v)
    x = v[valid]
    if len(x) < 3 or np.ptp(x) == 0:
        raise ValueError('Cần ít nhất 3 mẫu hữu hạn và thuộc tính không hằng.')
    meta = {'method':method}
    if method == RAW: y = x.copy()
    elif method in ('log10','ln','Box-Cox'):
        if np.any(x <= 0):
            raise ValueError('Phương pháp này yêu cầu mọi giá trị hợp lệ > 0.')
        if method == 'Box-Cox':
            y, lam = stats.boxcox(x)
            meta['lambda'] = float(lam)
        else: y = np.log10(x) if method=='log10' else np.log(x)
    elif method == 'log1p':
        if np.any(x <= -1): raise ValueError('log1p yêu cầu x > -1.')
        y = np.log1p(x)
    elif method == 'sqrt':
        if np.any(x < 0): raise ValueError('sqrt yêu cầu x >= 0.')
        y = np.sqrt(x)
    elif method == 'Cube root': y = np.cbrt(x)
    elif method == 'Yeo-Johnson':
        y, lam = stats.yeojohnson(x)
        meta['lambda'] = float(lam)
    elif method == 'asinh': y = np.arcsinh(x)
    elif method.startswith('Logit'):
        upper = 100. if method=='Logit (0–100%)' else 1.
        p = x/upper
        if np.any((p<=0)|(p>=1)): raise ValueError('Logit cần giá trị nằm nghiêm ngặt giữa 0 và giới hạn trên.')
        y = np.log(p)-np.log1p(-p)
        meta['upper'] = upper
    elif method in ('Normal score (rankit)','Rank / (N+1)'):
        rank = stats.rankdata(x,method='average')
        y = stats.norm.ppf((rank-.5)/len(x)) if method.startswith('Normal') else rank/(len(x)+1.)
        unique, ix = np.unique(x,return_index=True)
        meta.update(knots_x=unique.tolist(),knots_y=y[ix].tolist(),ties=int(len(x)-len(unique)))
    elif method == 'Z-score (standardization)':
        mean, sd = float(x.mean()), float(x.std(ddof=1))
        y = (x-mean)/sd
        meta.update(mean=mean,sd=sd)
    elif method == 'Median indicator (Z >= median)':
        med = float(np.median(x))
        y = (x>=med).astype(float)
        meta['median'] = med
    else: raise ValueError('Phép biến đổi không được hỗ trợ.')
    if not np.isfinite(y).all() or np.var(y) < 1e-24:
        raise ValueError('Biến đổi tạo giá trị không hữu hạn hoặc phương sai quá nhỏ.')
    result = np.full(v.shape,np.nan)
    result[valid] = y
    return result,meta


def normality(values):
    x = np.asarray(values,float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3 or np.ptp(x)==0:
        return dict(n=n,shapiro_n=0,shapiro_W=np.nan,shapiro_p=np.nan,
                    dagostino_p=np.nan,skewness=np.nan,excess_kurtosis=np.nan,qq_r2=np.nan)
    # Shapiro's p-value is not reliable for N>5000. Use a reproducible subset.
    sub = x if n<=5000 else x[np.random.default_rng(42).choice(n,5000,replace=False)]
    w,p = stats.shapiro(sub)
    _, (_,_,r) = stats.probplot(x,dist='norm')
    return dict(n=n,shapiro_n=len(sub),shapiro_W=float(w),shapiro_p=float(p),
                dagostino_p=float(stats.normaltest(x).pvalue) if n>=8 else np.nan,
                skewness=float(stats.skew(x,bias=False)),
                excess_kurtosis=float(stats.kurtosis(x,bias=False)) if n>=4 else np.nan,
                qq_r2=float(r*r))


def compare_methods(values):
    rows=[]
    for method in NORMALIZERS:
        try:
            y,m = transform_property(values,method)
            rows.append(dict(method=method,valid=True,**normality(y),
                             lambda_value=m.get('lambda',np.nan),reason=''))
        except (ValueError,RuntimeError,OverflowError,FloatingPointError) as exc:
            rows.append(dict(method=method,valid=False,reason=str(exc)))
    return pd.DataFrame(rows)


def preview(values, transformed, method, key):
    """Histograms and Q–Q plots with same sample support."""
    for label, vec, col in zip(['Trước: dữ liệu gốc','Sau: '+method],
                               [values,transformed],st.columns(2)):
        x = np.asarray(vec,float)
        x = x[np.isfinite(x)]
        if len(x)<3 or np.ptp(x)==0:
            col.info('Không đủ biến thiên để kiểm tra.')
            continue
        mu,sd=float(x.mean()),float(x.std(ddof=1))
        axis=np.linspace(x.min(),x.max(),180)
        fig=go.Figure(go.Histogram(x=x,histnorm='probability density',name='Mẫu',opacity=.75))
        fig.add_scatter(x=axis,y=stats.norm.pdf(axis,mu,sd),mode='lines',name='Normal tham chiếu')
        fig.update_layout(title=label,height=310,margin=dict(l=10,r=10,t=50,b=15))
        col.plotly_chart(fig,use_container_width=True,key=key+'hist'+label)
        (theory,ordered),(slope,intercept,_) = stats.probplot(x,dist='norm')
        qq=go.Figure(go.Scatter(x=theory,y=ordered,mode='markers',name='Mẫu',marker=dict(size=4)))
        qq.add_scatter(x=theory,y=slope*theory+intercept,mode='lines',name='Đường chuẩn')
        qq.update_layout(title='Q–Q · '+label,xaxis_title='Phân vị chuẩn lý thuyết',
                         yaxis_title='Phân vị mẫu',height=310,margin=dict(l=10,r=10,t=50,b=15))
        col.plotly_chart(qq,use_container_width=True,key=key+'qq'+label)
    table = pd.DataFrame([normality(values),normality(transformed)],index=['Gốc',method+' (sau)'])
    st.dataframe(table)
    st.caption('Shapiro–Wilk: p < 0,05 là dấu hiệu bác bỏ giả thuyết chuẩn; p ≥ 0,05 không chứng minh chuẩn. '
               'Với dữ liệu tương quan không gian, p chỉ mang tính chẩn đoán; trên 5.000 mẫu Shapiro dùng mẫu con cố định. '
               'Normal Score ép phân vị theo thứ hạng nên Q–Q đẹp không chứng minh mô hình không gian tốt.')


def qc_panel(raw, active, key, show_compare=True):
    choice=st.selectbox('Phương pháp biến đổi phân phối',METHODS,
                        index=METHODS.index(active) if active in METHODS else 0,key=key+'_method')
    try:
        y,meta=transform_property(raw,choice)
    except (ValueError,RuntimeError,OverflowError,FloatingPointError) as exc:
        st.warning(str(exc))
        return choice,None,None
    preview(raw,y,choice,key)
    if 'lambda' in meta: st.write('λ tối ưu (maximum likelihood):',round(meta['lambda'],6))
    if show_compare and st.checkbox('So sánh tất cả phương pháp hợp lệ',key=key+'_compare'):
        table=compare_methods(raw)
        st.dataframe(table,hide_index=True)
        ranked=table[table.valid & ~table.method.isin([RAW,'Normal score (rankit)'])].sort_values('qq_r2',ascending=False)
        if len(ranked):
            st.info('Ứng viên tham số gần chuẩn theo Q–Q R²: '+ranked.iloc[0].method+
                    '. Không tự áp dụng; cần kiểm tra ý nghĩa vật lý và variogram.')
        st.download_button('Tải bảng so sánh QC CSV',table.to_csv(index=False).encode('utf-8-sig'),
                           file_name='distribution_qc.csv',mime='text/csv',key=key+'_csv')
    st.caption('Z-score chỉ chuẩn hóa trung bình/độ lệch chuẩn; rank tạo phân phối gần đều; indicator là biến nhị phân. '
               'Các phép này không mặc nhiên tạo phân phối chuẩn. Không tự dịch số liệu, bỏ mẫu hay cắt ngoại lai.')
    return choice,y,meta


def updated_stats(old, y, meta):
    return dict(old,mean=float(y.mean()),variance=float(np.var(y,ddof=1)),
                minimum=float(y.min()),maximum=float(y.max()),median=float(np.median(y)),
                transformation=meta,normality=normality(y))
