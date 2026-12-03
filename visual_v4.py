"""Scientific plotting layer. Render-only resampling; raw results unchanged."""
from __future__ import annotations
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib import colormaps
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from itertools import combinations_with_replacement

INK='#20364a'; MUTED='#526779'; GRID='#dbe4ec'; MISSING='#e8edf2'; ACCENT='#087f83'
PALETTES={'Scientific':'viridis','GS+ Spectrum':'turbo','Terrain':'terrain','Cividis':'cividis','Thermal':'magma'}

def figure(size=(11,6)):
    return Figure(figsize=size,dpi=110,layout='constrained',facecolor='white')

def style(ax, title='', x='', y='', equal=False):
    ax.set(title=title,xlabel=x,ylabel=y)
    ax.title.set_fontsize(11); ax.title.set_fontweight('bold'); ax.title.set_color(INK)
    ax.tick_params(labelsize=9,colors=INK)
    for spine in ax.spines.values(): spine.set_color('#a8b9c6')
    ax.xaxis.set_major_locator(MaxNLocator(5)); ax.yaxis.set_major_locator(MaxNLocator(5))
    if equal: ax.set_aspect('equal',adjustable='box')

def title(fig, text):
    fig.suptitle(text,fontsize=15,fontweight='bold',color=INK)

def cmap_for(name):
    c=colormaps[PALETTES.get(name,name)].copy(); return c.with_extremes(bad=MISSING)

def limits(a):
    f=np.asarray(a)[np.isfinite(a)]
    if not len(f): return 0.,1.
    lo,hi=float(f.min()),float(f.max())
    if lo==hi: hi=lo+max(abs(lo)*.001,1e-10)
    return lo,hi

def refine(a, size=320):
    """Bilinear rendering only; retain missing support, no overshoot."""
    a=np.asarray(a,float); valid=np.isfinite(a)
    nx=max(a.shape[0], min(size, 650)); ny=max(a.shape[1],min(size,650))
    ij=np.meshgrid(np.linspace(0,a.shape[0]-1,nx),np.linspace(0,a.shape[1]-1,ny),indexing='ij')
    w=map_coordinates(valid.astype(float),ij,order=1,mode='nearest')
    num=map_coordinates(np.where(valid,a,0),ij,order=1,mode='nearest')
    return np.where(w>=1-1e-9,num/np.maximum(w,1e-12),np.nan)

def panel(fig, ax, x, y, z, label, *, palette='Scientific', mode='Smooth', norm=None, lines=False, equal=True, samples=None):
    """x/y are increasing vectors; z shape (len(y),len(x))."""
    x=np.asarray(x);y=np.asarray(y);z=np.asarray(z,float)
    ax.set_facecolor(MISSING)
    if not np.isfinite(z).any():
        ax.text(.5,.5,'No supported estimates',ha='center',va='center',transform=ax.transAxes,color=MUTED); return None
    if norm is None: norm=Normalize(*limits(z))
    cmap=cmap_for(palette)
    if mode=='Cells' or min(z.shape)<2:
        art=ax.pcolormesh(x,y,np.ma.masked_invalid(z),shading='nearest',norm=norm,cmap=cmap,rasterized=True)
    else:
        zz=refine(z,360)
        xx=np.linspace(x[0],x[-1],zz.shape[1]); yy=np.linspace(y[0],y[-1],zz.shape[0])
        if np.isfinite(zz).any():
            art=ax.contourf(xx,yy,np.ma.masked_invalid(zz),levels=np.linspace(norm.vmin,norm.vmax,100),norm=norm,cmap=cmap,corner_mask=False,extend='neither',antialiased=False)
            if lines and np.ptp(z[np.isfinite(z)])>0:
                ax.contour(xx,yy,np.ma.masked_invalid(zz),levels=np.linspace(norm.vmin,norm.vmax,9)[1:-1],colors=INK,linewidths=.35,alpha=.35,corner_mask=False)
        else:
            art=ax.pcolormesh(x,y,np.ma.masked_invalid(z),shading='nearest',norm=norm,cmap=cmap,rasterized=True)
    ax.set_xlim(x[0],x[-1]);ax.set_ylim(y[0],y[-1]);
    if samples is not None: ax.scatter(samples[:,0],samples[:,1],s=15,facecolor='white',edgecolor=INK,linewidth=.55,zorder=6)
    if equal: ax.set_aspect('equal',adjustable='box')
    cb=fig.colorbar(art,ax=ax,orientation="horizontal",shrink=.83,pad=.12,aspect=30);cb.set_label(label,fontsize=9);cb.locator=MaxNLocator(6);cb.update_ticks();cb.ax.tick_params(labelsize=8)
    return art

def plot_map(coords, values, grid, label, *, palette='Scientific', mode='Smooth', lines=True):
    x,y,pred,sd=grid;fig=figure((11,5.2)); a,b=fig.subplots(1,2)
    title(fig,f'2D interpolation | {label}')
    panel(fig,a,x[0,:],y[:,0],pred,label,palette=palette,mode=mode,lines=lines,samples=coords)
    ratio=np.ptp(x)/max(np.ptp(y),1e-15); equal=.25<=ratio<=4
    style(a,'Estimated property','X coordinate','Y coordinate',equal)
    if not equal: a.set_aspect('auto'); a.text(.02,.98,'Display aspect adjusted',transform=a.transAxes,va='top',fontsize=8,bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
    if np.isfinite(sd).any(): panel(fig,b,x[0,:],y[:,0],sd,'Estimation SD',palette='magma',mode=mode,lines=lines,samples=coords)
    else: b.text(.5,.5,'IDW: no kriging uncertainty',ha='center',va='center',transform=b.transAxes); b.set_xlim(x.min(),x.max());b.set_ylim(y.min(),y.max())
    style(b,'Estimation uncertainty','X coordinate','Y coordinate',equal)
    if not equal: b.set_aspect('auto')
    return fig

def surface_map(mat, counts, edges, label, *, min_pairs=3, normalize=True, smooth_display=True, sample_variance=None, palette='Scientific'):
    mat=np.asarray(mat,float);counts=np.asarray(counts);valid=(counts>=min_pairs)&np.isfinite(mat)
    if not valid.any(): raise ValueError('Không có ô đủ cặp; giảm số ô hoặc ngưỡng số cặp.')
    z=np.where(valid,mat,np.nan)
    if normalize:
        if sample_variance is None or sample_variance<=0: raise ValueError('Phương sai không hợp lệ.')
        z=z/sample_variance
    c=(edges[1:]+edges[:-1])/2;fig=figure((11,5.8));a,b=fig.subplots(1,2)
    title(fig,f'Directional continuity | {label}')
    # For sparse empirical map, retain original bins, smooth only where all adjacent cells supported.
    panel(fig,a,c,c,z,'γ / Var(Z)' if normalize else 'Semivariance',palette=palette,mode='Smooth' if smooth_display else 'Cells',lines=True,norm=Normalize(0,max(limits(z)[1],1e-12)))
    im=b.pcolormesh(edges,edges,counts,cmap='cividis',shading='flat');cb=fig.colorbar(im,ax=b,orientation='horizontal',shrink=.83,pad=.12,aspect=30);cb.set_label('Pair count per bin',fontsize=9)
    for ax,t in [(a,'Empirical variogram surface'),(b,'Actual pair support')]:
        style(ax,t,'ΔX','ΔY',True);ax.set_xlim(edges[0],edges[-1]);ax.set_ylim(edges[0],edges[-1]);ax.axhline(0,color='white',alpha=.55,lw=.7);ax.axvline(0,color='white',alpha=.55,lw=.7)
    a.text(.02,.02,'Grey = insufficient support',transform=a.transAxes,fontsize=8,bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
    return fig

def plot_3d(grid,label,*,palette='Scientific',mode='Smooth'):
    xx,yy,pred,_=grid; fig=figure((10,7)); ax=fig.add_subplot(projection='3d')
    # Full computed grid, no geometric resampling of the estimates.
    s=ax.plot_surface(xx,yy,pred,cmap=cmap_for(palette),rcount=xx.shape[0],ccount=xx.shape[1],linewidth=0,antialiased=True,shade=False)
    ax.set(xlabel='X coordinate',ylabel='Y coordinate',zlabel=label);ax.view_init(32,-135);ax.set_box_aspect((1.3,1,.65));title(fig,f'Property relief (2D domain) | {label}')
    fig.colorbar(s,ax=ax,shrink=.62,pad=.08,label=label);return fig

def plot_volume_slices(volume,label,depth_index=None,*,palette='Scientific',mode='Smooth',lines=True):
    xx,yy,zz,p,sd=volume; x=xx[:,0,0]; y=yy[0,:,0]; z=zz[0,0,:]; i,j,k=np.array(p.shape)//2
    if depth_index is not None: k=int(np.clip(depth_index,0,len(z)-1))
    fig=figure((11,7.5));axs=fig.subplots(2,2); norm=Normalize(*limits(p));title(fig,f'XYZ orthogonal sections | {label}')
    for ax,u,v,arr,t,xl,yl in [(axs[0,0],x,y,p[:,:,k].T,f'XY · Z={z[k]:.4g}','X','Y'),(axs[0,1],x,z,p[:,j,:].T,f'XZ · Y={y[j]:.4g}','X','Z'),(axs[1,0],y,z,p[i,:,:].T,f'YZ · X={x[i]:.4g}','Y','Z')]:
        panel(fig,ax,u,v,arr,label,palette=palette,mode=mode,norm=norm,lines=lines,equal=True);style(ax,t,xl,yl,True)
    ax=axs[1,1];panel(fig,ax,x,y,sd[:,:,k].T,'Estimation SD',palette='magma',mode=mode,lines=lines);style(ax,f'Uncertainty · Z={z[k]:.4g}','X','Y',True)
    return fig

def plot_volume_3d(volume,coords,values,label,max_points=3500,*,palette='Scientific',mode='Smooth',percentile=65,depth_down=False):
    from matplotlib.cm import ScalarMappable
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    xx,yy,zz,p,_=volume;x=xx[:,0,0];y=yy[0,:,0];z=zz[0,0,:];i,j,k=np.array(p.shape)//2
    fig=figure((11,7)); ax=fig.add_subplot(projection='3d'); cmap=cmap_for(palette);norm=Normalize(*limits(p));title(fig,f'XYZ volume | {label}')
    # Three actual orthogonal sections; colors encode property, not geometric elevation.
    for X,Y,Z,V in [(xx[:,:,k],yy[:,:,k],zz[:,:,k],p[:,:,k]),(xx[:,j,:],yy[:,j,:],zz[:,j,:],p[:,j,:]),(xx[i,:,:],yy[i,:,:],zz[i,:,:],p[i,:,:])]:
        # Resample only the rendered sections; mask any unsupported neighborhood.
        if mode=="Smooth":
            V=refine(V,90); uv=np.meshgrid(np.linspace(0,1,V.shape[0]),np.linspace(0,1,V.shape[1]),indexing="ij")
            def section_coord(A):
                return A[0,0]+uv[0]*(A[-1,0]-A[0,0])+uv[1]*(A[0,-1]-A[0,0])
            X,Y,Z=section_coord(X),section_coord(Y),section_coord(Z)
        rgba=cmap(norm(np.ma.masked_invalid(V))); rgba[...,3]=np.where(np.isfinite(V),1.,0.)
        ax.plot_surface(X,Y,Z,facecolors=rgba,rcount=X.shape[0],ccount=X.shape[1],linewidth=0,edgecolor="none",antialiased=False,shade=False)
    # Isosurface from actual finite volume, only complete grids to avoid artificial caps at holes.
    finite=p[np.isfinite(p)]; iso_note='Orthogonal sections'
    if len(finite) and np.all(np.isfinite(p)) and np.ptp(finite)>0:
        try:
            from skimage.measure import marching_cubes
            lev=float(np.percentile(finite,percentile))
            if finite.min()<lev<finite.max():
                verts,faces,_,_=marching_cubes(p,level=lev,spacing=(x[1]-x[0],y[1]-y[0],z[1]-z[0]),allow_degenerate=False)
                verts+=np.array([x[0],y[0],z[0]])
                poly=Poly3DCollection(verts[faces],facecolor=cmap(norm(lev)),edgecolor='none',alpha=.20);ax.add_collection3d(poly);iso_note=f'Sections + isosurface at P{percentile:g} = {lev:.4g}'
        except (ImportError,ValueError,RuntimeError): pass
    ax.scatter(*coords.T,s=10,c=INK,alpha=.5,depthshade=False,label='Observed samples');ax.legend(loc='upper left',fontsize=8)
    ax.set(xlim=(x[0],x[-1]),ylim=(y[0],y[-1]),zlim=(z[0],z[-1]),xlabel='X',ylabel='Y',zlabel='Z coordinate');ax.view_init(28,-125)
    # Aspect intentionally adjusted to show thin reservoirs; axes remain labeled.
    ax.set_box_aspect((1.25,1,.72));
    if depth_down: ax.invert_zaxis()
    ax.set_title(iso_note+' · display aspect adjusted',fontsize=10,color=MUTED)
    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=ax,shrink=.62,pad=.08,label=label);return fig

def trend_fit(coords, values, degree=1):
    coords=np.asarray(coords,float);values=np.asarray(values,float);center=coords.mean(0);scale=coords.std(0);scale=np.where(scale>0,scale,1)
    u=(coords-center)/scale; d=u.shape[1]; pairs=list(combinations_with_replacement(range(d),2)) if degree==2 else []
    def design(q):
        v=(np.asarray(q)-center)/scale
        return np.column_stack([np.ones(len(v)),v]+[v[:,i]*v[:,j] for i,j in pairs])
    a=design(coords);n,k=a.shape
    if n<=k or np.linalg.matrix_rank(a)<k: raise ValueError('Không đủ mẫu độc lập để fit xu hướng bậc này.')
    coef=np.linalg.lstsq(a,values,rcond=None)[0]; pred=a@coef;res=values-pred;ss=float(res@res);sst=float(np.sum((values-values.mean())**2));r2=1-ss/sst if sst>0 else float('nan')
    names=['Intercept']+list('XYZ'[:d])+[f'{"XYZ"[i]}*{"XYZ"[j]}' for i,j in pairs]
    return {'predict':lambda q:design(q)@coef,'pred':pred,'residual':res,'r2':r2,'adjusted_r2':1-(1-r2)*(n-1)/(n-k),'rmse':float(np.sqrt(ss/n)),'coefficients':dict(zip(names,map(float,coef))),'center':center,'scale':scale,'degree':degree}

def trend_figure(coords,values,label,degree=1,palette='Scientific'):
    if coords.shape[1]==1: return depth_trend(coords,values,label,degree)
    t=trend_fit(coords,values,degree);fig=figure((11,7));axs=fig.subplots(2,2);title(fig,f'Spatial trend | {label} · degree {degree} · adjusted R²={t["adjusted_r2"]:.3f}')
    for ax,vals,lab,cmap in [(axs[0,0],values,'Observed',palette),(axs[0,1],t['pred'],'Fitted trend',palette),(axs[1,0],t['residual'],'Residual','coolwarm')]:
        if coords.shape[1]==2 and lab=='Fitted trend':
            x=np.linspace(coords[:,0].min(),coords[:,0].max(),100);y=np.linspace(coords[:,1].min(),coords[:,1].max(),100);xx,yy=np.meshgrid(x,y);v=t['predict'](np.c_[xx.ravel(),yy.ravel()]).reshape(xx.shape)
            panel(fig,ax,x,y,v,label,palette=palette,lines=True,samples=coords)
        else:
            kw={};
            if lab=='Residual': m=max(np.abs(vals).max(),1e-12);kw={'vmin':-m,'vmax':m}
            im=ax.scatter(coords[:,0],coords[:,1],c=vals,cmap=cmap_for(cmap),s=38,edgecolor='white',linewidth=.4,**kw);fig.colorbar(im,ax=ax,shrink=.72,pad=.02,label=label)
        style(ax,lab+(' (XY projection)' if coords.shape[1]==3 else ''),'X','Y',True)
    ax=axs[1,1];ax.scatter(values,t['pred'],s=25,c=ACCENT,alpha=.8);lo=min(values.min(),t['pred'].min());hi=max(values.max(),t['pred'].max());ax.plot([lo,hi],[lo,hi],'--',color=MUTED);style(ax,'Observed vs trend (in-sample)','Observed','Fitted');ax.grid(alpha=.2)
    return fig,t

def neighborhood(coords,query,k=12,radius=None,vertical_scale=1):
    c=np.array(coords,float);q=np.array(query,float);s=np.ones(c.shape[1]);
    if c.shape[1]==3:s[2]=vertical_scale
    if k<1 or vertical_scale<=0 or (radius is not None and radius<=0) or not np.all(np.isfinite(q)):raise ValueError('Kiểm tra k, bán kính, hệ số Z và tọa độ.')
    d,ix=cKDTree(c*s).query(q*s,k=min(k,len(c)),distance_upper_bound=radius if radius is not None else np.inf);d=np.atleast_1d(d);ix=np.atleast_1d(ix);valid=np.isfinite(d)&(ix<len(c));return ix[valid],d[valid]

def neighborhood_figure(coords,values,query,k=12,radius=None,vertical_scale=1,
                        anisotropy_azimuth=None,anisotropy_ratio=1.0,
                        label='Property',selected_indices=None):
    coords=np.asarray(coords,float); values=np.asarray(values,float); query=np.asarray(query,float)
    from variogram_core import _metric_coords
    metric_coords=_metric_coords(coords,vertical_scale,anisotropy_azimuth,anisotropy_ratio)
    metric_query=_metric_coords(query.reshape(1,-1),vertical_scale,anisotropy_azimuth,anisotropy_ratio)[0]
    if selected_indices is None:
        tree=cKDTree(metric_coords)
        d,ix=tree.query(metric_query,k=min(k,len(coords)),distance_upper_bound=radius if radius is not None else np.inf)
        d=np.atleast_1d(d);ix=np.atleast_1d(ix);valid=np.isfinite(d)&(ix<len(coords));ix=ix[valid];d=d[valid]
    else:
        ix=np.asarray(selected_indices,dtype=int)
        d=np.linalg.norm(metric_coords[ix]-metric_query,axis=1)
        order=np.argsort(d);ix=ix[order];d=d[order]
    fig=figure((11,6));a=fig.add_subplot(121,projection='3d' if coords.shape[1]==3 else None);b=fig.add_subplot(122);title(fig,f'Search neighborhood | {len(ix)} / {k} samples')
    if coords.shape[1]==1:
        a.scatter(values,coords[:,0],c='#a9b9c7',s=20);a.scatter(values[ix],coords[ix,0],c=ACCENT,s=38,label='Neighbors');a.axhline(query[0],color='#cf4d30',label='Target depth')
        if radius is not None:a.axhspan(query[0]-radius,query[0]+radius,alpha=.10,color=ACCENT)
        a.invert_yaxis();style(a,'Depth neighborhood',label,'Depth');a.legend(fontsize=8)
    elif coords.shape[1]==3:
        a.scatter(*coords.T,c='#a9b9c7',s=12,alpha=.35);a.scatter(*coords[ix].T,c=ACCENT,s=34);a.scatter(*query,c='#cf4d30',marker='*',s=140);a.set(xlabel='X',ylabel='Y',zlabel='Z');a.set_box_aspect((1,1,.8))
        for p in coords[ix]:a.plot(*np.array([query,p]).T,c=ACCENT,lw=.7,alpha=.55)
        if radius is not None:
            theta=np.radians(float(anisotropy_azimuth or 0.0));ang=np.linspace(0,2*np.pi,100)
            major=np.array([np.sin(theta),np.cos(theta)]);minor=np.array([np.cos(theta),-np.sin(theta)])
            for lat in np.linspace(-np.pi/2,np.pi/2,7):
                ring=query[:2,None]+radius*np.cos(lat)*np.outer(major,np.cos(ang))+radius*float(anisotropy_ratio)*np.cos(lat)*np.outer(minor,np.sin(ang))
                zring=query[2]+radius/max(float(vertical_scale),1e-12)*np.sin(lat)*np.ones_like(ang)
                a.plot(ring[0],ring[1],zring,color='#c28a3b',lw=.8,ls='--',alpha=.75)
    else:
        from matplotlib.patches import Circle, Ellipse
        a.scatter(*coords.T,c='#a9b9c7',s=23);a.scatter(*coords[ix].T,c=ACCENT,s=37);a.scatter(*query,c='#cf4d30',marker='*',s=150,zorder=5)
        for p in coords[ix]:a.plot(*np.array([query,p]).T,c=ACCENT,lw=.8,alpha=.6)
        if radius is not None:
            if anisotropy_azimuth is not None and anisotropy_ratio<.999:
                patch=Ellipse(query,width=2*radius,height=2*radius*float(anisotropy_ratio),angle=90-float(anisotropy_azimuth),fill=False,ls='--',ec=MUTED,lw=1.6)
            else:patch=Circle(query,radius,fill=False,ls='--',ec=MUTED,lw=1.6)
            a.add_patch(patch);a.autoscale_view()
        style(a,'Search geometry','X','Y',True)
    b.barh(np.arange(len(ix)),d,color=ACCENT);b.set_yticks(np.arange(len(ix)),[f'#{i+1}' for i in ix]);b.invert_yaxis();style(b,'Effective distance to target','Distance','Sample ID');b.grid(axis='x',alpha=.18)
    tab=pd.DataFrame(coords[ix],columns=['Depth'] if coords.shape[1]==1 else list('XYZ'[:coords.shape[1]]));tab.insert(0,'sample_id',ix+1);tab['distance']=d;tab[label]=values[ix];return fig,tab

def cv_figure(df,metrics):
    d=df.dropna(subset=['predicted','observed']);o=d.observed.to_numpy();p=d.predicted.to_numpy();r=p-o;fig=figure((10,5.2));a,b=fig.subplots(1,2);title(fig,f'Leave-one-out validation | RMSE={metrics["RMSE"]:.4g} · N={len(d)}')
    lo=min(o.min(),p.min());hi=max(o.max(),p.max());a.scatter(o,p,c=ACCENT,s=28,alpha=.8);a.plot([lo,hi],[lo,hi],'--',color=MUTED);style(a,'Predicted vs observed','Observed','Predicted',True);a.grid(alpha=.2)
    b.hist(r,bins='auto',color=ACCENT,edgecolor='white');b.axvline(0,ls='--',c=INK);style(b,'Prediction error distribution','Predicted − observed','Count');return fig


def plot_profile(coords, values, grid, label, **opts):
    d,p,sd=grid; fig=figure((10,7));a,b=fig.subplots(1,2,sharey=True)
    title(fig,f'1D depth interpolation | {label}')
    a.plot(p,d,color=ACCENT,lw=2,label='Estimate');a.scatter(values,coords[:,0],s=25,c=INK,edgecolor='white',linewidth=.5,label='Observed',zorder=4)
    if np.isfinite(sd).any():
        a.fill_betweenx(d,p-1.96*sd,p+1.96*sd,color=ACCENT,alpha=.13,label='Estimate ± 1.96 SD (indicative)')
        b.plot(sd,d,color='#a04757',lw=2); b.fill_betweenx(d,0,sd,color='#a04757',alpha=.13)
    else: b.text(.5,.5,'IDW: no kriging SD',ha='center',transform=b.transAxes)
    style(a,'Property profile',label,'Depth (input units)');style(b,'Estimation uncertainty','Estimation SD','Depth (input units)');a.invert_yaxis();a.legend(fontsize=8);a.grid(alpha=.22);b.grid(alpha=.22)
    return fig


def depth_trend(coords,values,label,degree):
    t=trend_fit(coords,values,degree);fig=figure((10,7));a,b=fig.subplots(1,2,sharey=True);d=np.linspace(coords[:,0].min(),coords[:,0].max(),300)
    title(fig,f'Depth trend | {label} · adjusted R²={t["adjusted_r2"]:.3f}')
    a.scatter(values,coords[:,0],s=25,c=INK,label='Observed');a.plot(t['predict'](d[:,None]),d,color=ACCENT,lw=2,label='Trend');a.legend();b.scatter(t['residual'],coords[:,0],s=25,c=ACCENT);b.axvline(0,ls='--',color=MUTED)
    style(a,'Observed and trend',label,'Depth');style(b,'Residuals','Observed − trend','Depth');a.invert_yaxis();a.grid(alpha=.2);b.grid(alpha=.2);return fig,t
