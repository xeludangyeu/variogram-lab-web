import unittest
import numpy as np
from distribution_qc import RAW, transform_property, normality, compare_methods

class DistributionQC(unittest.TestCase):
    def test_lognormal(self):
        x=np.exp(np.random.default_rng(42).normal(size=2000))
        y,m=transform_property(x,'ln')
        np.testing.assert_allclose(y,np.log(x))
        self.assertLess(abs(normality(y)['skewness']),abs(normality(x)['skewness']))
    def test_domain_and_missing(self):
        x=np.array([-2.,0.,1.,3.,np.nan])
        with self.assertRaises(ValueError): transform_property(x,'Box-Cox')
        y,m=transform_property(x,'Yeo-Johnson')
        self.assertTrue(np.isnan(y[-1]))
        self.assertTrue(np.isfinite(y[:-1]).all())
        self.assertIn('lambda',m)
    def test_rank_ties(self):
        x=np.array([1.,1.,2.,3.,9.])
        y,m=transform_property(x,'Normal score (rankit)')
        self.assertEqual(y[0],y[1])
        self.assertEqual(m['ties'],1)
    def test_original_and_comparison(self):
        x=np.arange(1.,20.)
        y,_=transform_property(x,RAW)
        np.testing.assert_array_equal(x,y)
        self.assertFalse(compare_methods(x).set_index('method').loc['Logit (0–1)','valid'])
