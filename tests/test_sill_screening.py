import unittest
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from variogram_core import screen_unstable_lags, estimate_empirical_sill, model_gamma, plot_variograms, fit_manual


def frame(vals, pairs):
    n=len(vals)
    return pd.DataFrame({
        'lag_id':list(range(1,n+1)),
        'lag_from':np.arange(n)*100.,
        'lag_to':(np.arange(n)+1)*100.,
        'mean_distance':(np.arange(n)+.5)*100.,
        'semivariance':vals,
        'pairs':pairs,
        'used_for_fit':np.isfinite(vals) & (np.asarray(pairs)>0)})


class SillScreening(unittest.TestCase):
    def test_sparse_lags_are_preserved_but_not_fitted(self):
        a=frame([1,2,3,4,5,6,7,8],[100,100,120,100,110,80,2,1])
        b=screen_unstable_lags(a,enabled=True,relative_support=.3)
        self.assertEqual(int(b.used_for_fit.sum()),6)
        self.assertEqual(int(a.used_for_fit.sum()),8)
        self.assertEqual(list(a.semivariance),list(b.semivariance))
        self.assertTrue('Ít cặp' in b.exclusion_reason.iloc[-1])
        self.assertEqual(list(b.used_for_fit),[True]*6+[False]*2)
        c=screen_unstable_lags(a,enabled=False)
        self.assertTrue(c.used_for_fit.all())

    def test_plateau_detected(self):
        df=frame([2,5,8,10,11.0,11.2,10.9,11.1], [55]*8)
        est=estimate_empirical_sill(df,tolerance=.16)
        self.assertTrue(est['found'])
        self.assertGreater(est['value'],10.5)
        self.assertLess(est['value'],11.4)
        self.assertGreaterEqual(len(est['lag_ids']),3)

    def test_steep_rising_variogram_has_no_plateau(self):
        df=frame([1,2,3,4,5,6,7,8], [55]*8)
        est=estimate_empirical_sill(df,tolerance=.10)
        self.assertFalse(est['found'])
        self.assertIsNone(est['value'])

    def test_insufficient_accepted_lags_has_no_plateau(self):
        a=frame([1,2,3,4,5],[50,40,3,2,1])
        b=screen_unstable_lags(a,enabled=True,relative_support=.5)
        self.assertFalse(estimate_empirical_sill(b)['found'])

    def test_fitted_sill_is_independent_from_plateau(self):
        df=frame([2,3,4,4,4,4], [40]*6)
        fitted=fit_manual(df,'Spherical',.1,5,500,None)
        plateau=estimate_empirical_sill(df)
        self.assertEqual(fitted.sill,5)
        self.assertTrue(plateau['found'])
        self.assertLess(plateau['value'],5)
        fig=plot_variograms(df,{},fitted,'test',3.5,plateau)
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            f=Path(d)/'chart.png'
            fig.savefig(f)
            self.assertTrue(f.is_file())


if __name__=='__main__': unittest.main()
