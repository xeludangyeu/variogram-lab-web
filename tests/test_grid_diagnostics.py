import unittest
import numpy as np
from grid_diagnostics import counts_from_spacing, grid_figure, sensitivity, scaled_shape

class GridDiagnostics(unittest.TestCase):
    def test_spacing(self):
        shape, clipped = counts_from_spacing([100,65,10],[30,20,2],[(3,32)]*3)
        self.assertEqual(shape,(5,5,6))
        self.assertFalse(clipped)
        self.assertTrue(counts_from_spacing([100],[.1],[(3,32)])[1])

    def test_preview(self):
        coords = np.array([[0.,0.,0.],[1.,2.,3.]])
        fig = grid_figure(coords,['X','Y','Z'],(3,4,5),groups=np.array(['A','B']))
        self.assertEqual(len(fig.data),3)

    def test_common_probe_linear_field(self):
        def run(shape):
            points = np.column_stack([a.ravel() for a in np.meshgrid(
                *[np.linspace(0,1,n) for n in shape],indexing='xy')])
            return points, np.column_stack([points.sum(axis=1),2*points[:,0]])
        table = sensitivity(run,[(3,4),(5,6)],['A','B'],np.zeros(2),np.ones(2))
        self.assertEqual(len(table),4)
        self.assertLess(table.rmse_vs_fine.max(),1e-12)
        self.assertTrue((table.common_probes==441).all())
        self.assertTrue((table.seconds>=0).all())

    def test_budget(self):
        self.assertLessEqual(np.prod(scaled_shape((35,35,20),[(4,35),(4,35),(3,20)],1.5,1000)),1000)
