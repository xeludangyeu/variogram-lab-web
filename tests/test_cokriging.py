import io
from pathlib import Path
import unittest
import zipfile
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from cokriging import Model, empirical, fit, grid, holdout, predict, prepare
from cokriging_ui import result_zip
from grid_settings import suggest_grid

ROOT = Path(__file__).resolve().parents[1]


class CokrigingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.x = rng.uniform(0, 10, (65, 3))
        a = np.sin(self.x[:,0] / 3) + self.x[:,2]/5
        self.v = np.column_stack([a, -2*a + rng.normal(0,.1,len(a))])
        self.model = Model(np.diag([.12,.2]), np.array([[1.,-.7],[-.7,1.]]), 6.,
                           np.zeros(2), np.ones(2))

    def test_signed_cross_and_separate_support(self):
        vals = np.array([[1,4],[2,np.nan],[3,2],[4,1]], dtype=float)
        t = empirical(np.arange(4)[:,None], vals, 3, 1)
        np.testing.assert_equal(t.pairs.to_numpy(), [6,3,3])
        self.assertAlmostEqual(t.gamma.iloc[2], -(4+9+1)/6)

    def test_exact_interpolation_and_variance(self):
        pred, var = predict(self.x, self.v, self.x[:4], self.model, 9)
        np.testing.assert_allclose(pred, self.v[:4], atol=1e-12)
        np.testing.assert_allclose(var, 0, atol=1e-12)
        p, pv = predict(self.x,self.v,self.x[:4]+.12,self.model,9)
        shifted, _ = predict(self.x,self.v+[4,-9],self.x[:4]+.12,self.model,9)
        np.testing.assert_allclose(shifted, p+[4,-9])
        self.assertTrue((pv >= 0).all())

    def test_secondary_influences_primary_and_zero_cross_reduces_to_ok(self):
        v = self.v.copy()
        v[0,0] = np.nan
        p, _ = predict(self.x,v,self.x[:1],self.model,10)
        v[0,1] += 5
        q, _ = predict(self.x,v,self.x[:1],self.model,10)
        self.assertGreater(abs(p[0,0] - q[0,0]), .1)
        self.model.sill = np.eye(2)
        ck, vc = predict(self.x,v,self.x[:3],self.model,10)
        ok, vo = predict(self.x,v,self.x[:3],self.model,10,True)
        np.testing.assert_allclose(ck,ok,atol=1e-12)
        np.testing.assert_allclose(vc,vo,atol=1e-12)

    def test_training_fit_psd_and_grid_mask(self):
        m, t = fit(self.x, self.v, 8, 10)
        self.assertGreater(np.linalg.eigvalsh(m.sill).min(), 0)
        self.assertGreater(np.linalg.eigvalsh(m.nugget).min(), 0)
        _, pred, v = grid(self.x,self.v,m,1,8,8)
        self.assertTrue(np.isnan(pred[0]).all())
        self.assertTrue(np.isfinite(pred).any())
        self.assertGreaterEqual(np.nanmin(v),0)
        cv, ids = holdout(self.x,self.v,np.arange(len(self.x))//5,8,10,10)
        self.assertTrue((cv.n == 5*len(ids)).all())

    def test_prepare_handles_missing_duplicates_and_log(self):
        df = pd.DataFrame(self.x, columns=list('XYZ'))
        df['a'],df['b'] = self.v[:,0],np.exp(self.v[:,1])
        df['well'] = np.arange(len(df))//5
        repeat = df.iloc[:1].copy()
        repeat['a'] += 2
        df.loc[1,'b'] = -999
        x,v,g,merged = prepare(pd.concat([df,repeat],ignore_index=True), list('XYZ'), ['a','b'], [-999], True,'well')
        self.assertEqual(merged,1)
        self.assertEqual(np.isnan(v).sum(),1)
        idx = np.flatnonzero((x == self.x[0]).all(axis=1))[0]
        self.assertAlmostEqual(v[idx,0],self.v[0,0]+1)
        self.assertAlmostEqual(v[idx,1],self.v[0,1]/np.log(10))
        self.assertEqual(g[idx],'0')

    def test_results_archive(self):
        m,t = fit(self.x, self.v, 8, 10)
        targets,est,var = grid(self.x,self.v,m,1,7,8)
        data = result_zip(list('XYZ'), ['a','b'],{},m,t,targets,est,var,None)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            saved = pd.read_csv(archive.open('grid.csv'))
            self.assertEqual(len(saved), 7**3)
            np.testing.assert_allclose(saved.estimate_b, est[:,1], equal_nan=True)

    def test_rectangular_grid_and_well_based_spacing(self):
        xyz = np.array([[x,y,z] for x in [0.,20.,40.] for y in [0.,20.] for z in [0.,5.,10.]])
        wells = np.repeat(np.arange(6), 3)
        shape = suggest_grid(xyz, [(2,32)]*3, np.ptp(xyz,axis=0), wells)
        self.assertEqual(shape, (5,3,3))
        for dim, counts in [(2,(6,8)),(3,(5,7,9))]:
            x = self.x[:,:dim]
            target,est,var = grid(x,self.v,self.model,1.,counts,8)
            self.assertEqual(len(est), np.prod(counts))
            self.assertEqual(tuple(len(np.unique(col)) for col in target.T), counts)
            self.assertTrue(np.isfinite(var).any())

    def test_ui_demo_analysis_validation_and_invalidation(self):
        app = AppTest.from_file(str(ROOT/'streamlit_app.py'), default_timeout=50).run()
        next(b for b in app.button if b.label == 'Tính variogram và co-kriging').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('plotly_chart')), 4)
        app.checkbox(key='ck_png').check().run()
        self.assertFalse(app.exception)
        self.assertIn('Tải ảnh 3D PNG', [b.label for b in app.get('download_button')])
        app.button(key='ck_validate').click().run()
        self.assertFalse(app.exception)
        self.assertIn('ck_cv', app.session_state)
        app.radio(key='ck_grid_3_mode').set_value('Tự động').run()
        self.assertNotIn('ck_result', app.session_state)
        self.assertFalse(app.exception)
        app.radio(key='ck_grid_3_mode').set_value('Thủ công').run()
        app.number_input(key='ck_grid_3_Z').set_value(8).run()
        next(b for b in app.button if b.label == 'Tính variogram và co-kriging').click().run()
        self.assertFalse(app.exception)
        targets = app.session_state['ck_result'][2][0]
        self.assertEqual(len(targets), 12*12*8)
        app.checkbox(key='ck_log').check().run()
        self.assertFalse(app.exception)
        self.assertNotIn('ck_result', app.session_state)


if __name__ == '__main__':
    unittest.main()
