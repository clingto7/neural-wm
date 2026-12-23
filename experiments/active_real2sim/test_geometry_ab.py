import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import geometry_ab
import m32
from test_m31_world import camera


class GeometryComparison(unittest.TestCase):
    def test_irregular_footprint_with_off_grid_origin(self):
        # Stepped footprint large enough for the legacy 3-cell cut threshold.
        rows = [[-.043, -.037+j*.01, 0., .057 if j < 4 else -.003,
                 -.037+(j+1)*.01, .02 if j < 4 else .03] for j in range(9)]
        world = dict(boxes_m=rows, cell_m=.01, origin_m=[.043, .037, .12])
        candidate = geometry_ab.compact(world)
        np.testing.assert_allclose(candidate['boxes_m'], [
            [-.043, -.037, 0, -.003, .053, .03], [-.003, -.037, 0, .057, .003, .02]])
        self.assertEqual(len(world['boxes_m']), 9)

    def test_first_pair_and_shared_physics(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root)/'public.jsonl'
            log.write_text(json.dumps(dict(top=camera(0), wrist=camera(3)))+'\n{}\n')
            out = Path(root)/'ab'
            result = geometry_ab.build(log, out)
            self.assertEqual(result['line'], 1)
            self.assertAlmostEqual(result['footprint_iou_vs_rows'], 1.)
            self.assertGreater(result['rows_boxes'], result['partition_boxes'])
            a, b = [json.loads((out/f'{name}.json').read_text()) for name in ('rows', 'partition')]
            self.assertEqual(a['belief'], b['belief'])
            self.assertEqual(a['world']['origin_m'], b['world']['origin_m'])
            self.assertNotEqual(m32.model_xml(a), m32.model_xml(b))
            track = np.array(json.loads((out/'tool.json').read_text()))
            self.assertEqual(track.shape, (500, 3))
            np.testing.assert_allclose(track[-1]-track[0], [.08, 0, 0])

    def test_explicit_mesh_prior_rescales_without_mutating_observations(self):
        world = dict(boxes_m=[[-.05,-.06,0,.03,.05,.04]],origin_m=[.1,.1,0])
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)/'asset.npz'
            np.savez(src,boxes=[[0.,0.,.04,.04]],height=.03,
                     vertices=[[-.04,-.04,-.015],[.04,.04,.015]],faces=[])
            prior,verts,_=geometry_ab.register_prior(world,src)
            np.testing.assert_allclose(prior['boxes_m'],world['boxes_m'])
            np.testing.assert_allclose(verts,[[-.05,-.06,0],[.03,.05,.04]])
            self.assertNotIn("prior",world)
            self.assertIn("prior",prior)
