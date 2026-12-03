import unittest
import numpy as np
from visual_v4 import refine, trend_fit, neighborhood, plot_map, plot_volume_3d, plot_volume_slices, surface_map
from variogram_core import leave_one_out, fit_all, variogram

class VisualTests(unittest.TestCase):
    def test_mask_and_bounds(self):
        a=np.array([[1.,2.,3.],[4.,np.nan,5.],[6.,7.,8.]])
        copy=a.copy();b=refine(a,51)
        np.testing.assert_equal(a,copy);self.assertTrue(np.isnan(b[25,25]));self.assertGreaterEqual(np.nanmin(b),1);self.assertLessEqual(np.nanmax(b),8)
    def test_linear_trend(self):
        rng=np.random.default_rng(2);c=rng.normal(size=(30,3));v=2+c@np.array([3.,-1.,5.]);t=trend_fit(c,v)
        np.testing.assert_allclose(t['pred'],v,atol=1e-10);self.assertAlmostEqual(t['r2'],1)
    def test_neighborhood(self):
        c=np.array([[0,0,1],[2,0,0],[3,0,0],[0,1,0]],float)
        ix,d=neighborhood(c,[0,0,0],3,2.5,3);np.testing.assert_array_equal(ix,[3,1]);np.testing.assert_allclose(d,[1,2])
    def test_map_draw(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        x,y=np.meshgrid(np.arange(10.),np.arange(7.));p=x+y;sd=p*.1;p[0,0]=np.nan
        f=plot_map(np.array([[1,2],[5,3]]),np.array([3,8]),(x,y,p,sd),'Test');FigureCanvasAgg(f).draw();self.assertEqual(len(f.axes),4)
    def test_volume_draw(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        x,y,z=np.meshgrid(np.arange(5.),np.arange(6.),np.arange(4.),indexing='ij');p=x+y+z;v=(x,y,z,p,p*.1);c=np.c_[x.ravel(),y.ravel(),z.ravel()]
        for f in [plot_volume_slices(v,'Test'),plot_volume_3d(v,c,p.ravel(),'Test')]:FigureCanvasAgg(f).draw()
    def test_surface_mask(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        m=np.arange(25.).reshape(5,5);n=np.ones_like(m)*4;n[0,0]=0
        f=surface_map(m,n,np.arange(6.),'Test',sample_variance=2);FigureCanvasAgg(f).draw();self.assertEqual(len(f.axes),4)
    def test_cv_radius(self):
        c=np.c_[np.arange(20.),np.sin(np.arange(20.))];v=np.sin(np.arange(20.)/3);fit=fit_all(variogram(c,v,10,1))[0]
        with self.assertRaises(ValueError):leave_one_out(c,v,fit,max_radius=.01)
