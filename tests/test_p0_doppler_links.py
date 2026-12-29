import copy
import unittest

import numpy as np

from tools.temporal_vis.plot_p0_doppler_links import case_arrays, plt, spatial_links


class SpatialLinksTests(unittest.TestCase):
    def setUp(self):
        same = [True,False]*5
        self.case = dict(scene='1',order=12,query=5,footprint=[[-1,-1],[-1,1],[1,1],[1,-1]],
            pool=dict(relative=np.arange(30).reshape(10,3).tolist(), id=list(range(10)),
                      same=same,original=list(range(8)),guided=list(range(2,10))),
            attention=dict(id=[0]*16+list(range(8)),same=[False]*16+same[:8],
                           original=[1/24]*24,guided=[1/32]*16+[1/16]*8))

    def test_connections_and_shared_attention_scale(self):
        fig = spatial_links('knn',[self.case])
        try:
            original, ranking, attention = fig.axes
            for ax in fig.axes:
                self.assertEqual(len(ax.lines),8)
                np.testing.assert_allclose(ax.get_xlim(),original.get_xlim())
                np.testing.assert_allclose(ax.get_ylim(),original.get_ylim())
            for i,(before,after) in enumerate(zip(original.lines,attention.lines)):
                np.testing.assert_array_equal(before.get_xydata(),after.get_xydata())
                np.testing.assert_allclose(after.get_linewidth()/before.get_linewidth(),1.5)
                np.testing.assert_array_equal(ranking.lines[i].get_xydata()[-1],
                                              self.case['pool']['relative'][i+2][:2])
            self.assertEqual(len({line.get_linewidth() for line in ranking.lines}),1)
        finally:
            plt.close(fig)

    def test_rejects_mismatched_point_order_and_invalid_attention(self):
        bad = copy.deepcopy(self.case)
        bad['attention']['id'][-1] = 9
        with self.assertRaises(ValueError):
            case_arrays(bad)
        bad = copy.deepcopy(self.case)
        bad['attention']['guided'][0] = -.1
        with self.assertRaises(ValueError):
            case_arrays(bad)


if __name__ == '__main__':
    unittest.main()
