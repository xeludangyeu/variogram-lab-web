import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from variogram_core import (Dataset, read_data, prepare_xyz, variogram,
     variogram_surface, fit_all, create_volume, leave_one_out,
     plot_variograms, plot_volume_slices, plot_volume_3d, export_run)

class XYZ3DTests(unittest.TestCase):
    def setUp(self):
        x, y, zz = np.meshgrid(np.linspace(0, 1000, 5),
                               np.linspace(0, 700, 5),
                               np.linspace(100, 300, 4), indexing='ij')
        prop = 0.12 + 0.03 * np.cos(x / 500) + 0.025 * np.sin(y / 350) + 0.008 * (zz - 100) / 200
        self.frame = pd.DataFrame({'Easting_m':x.ravel(),'Northing_m':y.ravel(),
                                   'TVD_m':zz.ravel(),'Porosity':prop.ravel()})
        self.ds=Dataset(self.frame,'SYNTHETIC XYZ TEST','memory','test')
        self.coords,self.z,self.stats=prepare_xyz(self.ds,'Easting_m','Northing_m','Porosity',
                                                  coordinate_zcol='TVD_m')
        self.active=800.;self.interval=100.

    def test_3d_coordinates_clean(self):
        self.assertEqual(self.coords.shape,(100,3))
        self.assertEqual(self.stats['dimension'],3)
        self.assertEqual(self.stats['geometry_rank'],3)

    def test_true_3d_lags_different_from_2d(self):
        v3=variogram(self.coords,self.z,800,100,vertical_scale=2.)
        v2=variogram(self.coords[:,:2],self.z,800,100)
        self.assertNotEqual(v3.pairs.sum(),v2.pairs.sum())
        self.assertTrue(np.isfinite(v3.semivariance).any())

    def test_directional_horizontal_vertical(self):
        iso=variogram(self.coords,self.z,800,100,vertical_scale=3.)
        hori=variogram(self.coords,self.z,800,100,azimuth=0.,vertical_scale=3.,direction='horizontal')
        vert=variogram(self.coords,self.z,800,100,vertical_scale=3.,direction='vertical',dip_tolerance=22.5)
        self.assertGreater(vert.pairs.sum(),0)
        self.assertGreater(hori.pairs.sum(),0)
        self.assertLess(vert.pairs.sum(),iso.pairs.sum())
        self.assertLess(hori.pairs.sum(),iso.pairs.sum())

    def test_3d_surface_requires_vertical_band(self):
        with self.assertRaisesRegex(ValueError,'vertical_band'):
            variogram_surface(self.coords,self.z,500,11,2)
        m,c,e=variogram_surface(self.coords,self.z,500,11,2,vertical_band=70)
        self.assertEqual(m.shape,(11,11))
        self.assertGreater(c.sum(),0)

    def test_volume_kriging_shapes_and_plot(self):
        iso=variogram(self.coords,self.z,self.active,self.interval)
        best=fit_all(iso)[0]
        volume=create_volume(self.coords,self.z,best,nx=8,ny=7,nz=5,neighbors=10,
                             vertical_scale=2)
        self.assertEqual(volume[3].shape,(8,7,5))
        self.assertTrue(np.isfinite(volume[3]).any())
        self.assertTrue(np.isfinite(volume[4]).any())
        self.assertIsNotNone(plot_volume_slices(volume,'Porosity'))
        self.assertIsNotNone(plot_volume_3d(volume,self.coords,self.z,'Porosity'))
        directions={0.:variogram(self.coords,self.z,self.active,self.interval,
                                azimuth=0.,direction='horizontal'),
                    'Vertical':variogram(self.coords,self.z,self.active,self.interval,direction='vertical')}
        self.assertIsNotNone(plot_variograms(iso,directions,best,'Porosity',self.stats['variance']))
        cv,metrics=leave_one_out(self.coords,self.z,best,neighbors=8,vertical_scale=2)
        self.assertIn('zcoord',cv.columns)
        self.assertGreater(metrics['n'],0)
        with tempfile.TemporaryDirectory() as td:
            export_run(td,'Demo','Porosity',self.stats,{'mode':'3D'},iso,directions,
                       [best],best,coords=self.coords,z=self.z,grid=volume,cv=cv,cv_metrics=metrics)
            self.assertTrue(Path(td,'interpolation_volume_3D.csv').exists())
            self.assertTrue(Path(td,'directional_Vertical.csv').exists())
            self.assertTrue(Path(td,'analysis.json').exists())

    def test_reject_coplanar_for_volume(self):
        coords=self.coords.copy()
        coords[:,2]=100.0
        iso=variogram(coords,self.z,self.active,self.interval)
        f=fit_all(iso)[0]
        with self.assertRaisesRegex(ValueError,'khối 3D'):
            create_volume(coords,self.z,f,nx=6,ny=6,nz=3)

    def test_las_valid_curves_not_xy(self):
        ds=read_data(str(Path(__file__).parent.parent/'examples'/'SYNTHETIC_WELL_LOG.las'))
        self.assertEqual(len(ds.frame),98)
        self.assertEqual(ds.frame['PermPetrophysic (mD)'].count(),50)
        self.assertEqual(ds.frame['PoroPetrophysic (m3/m3)'].count(),50)
        self.assertFalse(any('Easting' in c or 'Northing' in c for c in ds.frame.columns))
        with self.assertRaises(ValueError):
            prepare_xyz(ds,'DEPT (m)','DEPT (m)','PoroPetrophysic (m3/m3)',coordinate_zcol='DEPT (m)')

if __name__=='__main__':
    unittest.main()
