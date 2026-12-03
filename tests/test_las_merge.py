import tempfile
import unittest
from pathlib import Path
import pandas as pd
from las_join_wellpath import combine_las_survey

ROOT=Path(__file__).resolve().parent.parent
class LASJoinTests(unittest.TestCase):
    def test_requires_depth_confirmation(self):
        with tempfile.TemporaryDirectory() as td:
            file=Path(td,'survey.csv')
            pd.DataFrame({'MD':[2200,3500],'X':[0,100], 'Y':[1000,1010], 'TVD':[2190,3440]}).to_csv(file,index=False)
            with self.assertRaisesRegex(ValueError,'Measured Depth'):
                combine_las_survey(str(ROOT/'examples'/'SYNTHETIC_WELL_LOG.las'),str(file),str(Path(td,'out.csv')),
                   'PoroPetrophysic (m3/m3)')

    def test_survey_merge_excludes_outside_and_uses_true_coordinates(self):
        with tempfile.TemporaryDirectory() as td:
            file=Path(td,'survey.csv')
            pd.DataFrame({'MD':[2400,3000,3500],
                          'X':[2000,2400,3100], 'Y':[5000,5200,6000], 'TVD':[2390,2950,3380]}).to_csv(file,index=False)
            out=Path(td,'out.csv')
            merged=combine_las_survey(str(ROOT/'examples'/'SYNTHETIC_WELL_LOG.las'),str(file),str(out),
                    'PoroPetrophysic (m3/m3)',depth_is_md=True)
            self.assertTrue(len(merged)>0)
            self.assertTrue((merged.MD>=2400).all())
            self.assertTrue((merged.MD<=3500).all())
            self.assertTrue((merged.X>=2000).all())
            self.assertTrue(out.exists())

if __name__=='__main__': unittest.main()
