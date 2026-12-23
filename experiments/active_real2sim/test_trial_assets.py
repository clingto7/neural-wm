import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from m34 import digest
from m33 import load_clip
from test_m33 import sweep
from trial_assets import prepare, reduce_segment, gpu_worker


class Assets(unittest.TestCase):
    def test_decimation(self):
        rows=sweep()
        sample=rows[1]['samples']
        sample['top']=[dict(sample['top'][0],time_s=i/1000) for i in range(1,101)]
        lines=[json.dumps(r)+'\n' for r in rows]
        reduced=reduce_segment(lines)
        self.assertLess(sum(map(len,reduced)),sum(map(len,lines)))
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'sensor'
            path.write_text(''.join(lines))
            a=load_clip(path)
            path.write_text(''.join(reduced))
            b=load_clip(path)
        self.assertEqual(a['frames'],b['frames'])
        for k in ('times','tcp','indices','frame_ids'):
            np.testing.assert_array_equal(a[k],b[k])

    def test_binding(self):
        world=dict(cell_m=.01,origin_m=[0,0,0],boxes_m=[[0,0,0,.03,.03,.04]])
        frame=dict(top={'K':1},wrist={'K':2})
        w=dict(world,pair_sha256=digest((frame['top'],frame['wrist'])),
               proxy='registered',registration={},surface=dict(example=1))
        w['boxes_m']=[[0,0,0,.03,.025,.04]]
        with tempfile.TemporaryDirectory() as tmp:
            cache=Path(tmp)/'mesh'
            cache.write_text(json.dumps(dict(world=w)))
            model,name,_=prepare('mesh',world,frame,cache,Path(tmp))
            self.assertEqual(name,'raster')
            self.assertNotIn('surface',model)
            self.assertEqual(model['visual_sha256'],digest(w['surface']))
            hybrid,_,_=prepare('mesh-depth',world,frame,cache,Path(tmp))
            self.assertEqual(hybrid['visual_sha256'],model['visual_sha256'])
            self.assertNotEqual(hybrid['boxes_m'],model['boxes_m'])
            self.assertEqual(hybrid['boxes_m'],world['boxes_m'])
            frame['wrist']['K']=3
            with self.assertRaisesRegex(ValueError,'source differs'):
                prepare('mesh',world,frame,cache,Path(tmp))
            with self.assertRaisesRegex(ValueError,'artifact mismatch'):
                gpu_worker(dict(visual={},refinement=dict(renderer='raster'),models=[dict(world=model)]))

class Guard(unittest.TestCase):
    def test_strict_per_probe(self):
        from probe_guard import decide
        self.assertTrue(decide([.3,.4],[.2,.4]))
        self.assertFalse(decide([.3,.4],[.1,.41]))
        self.assertFalse(decide([.3,.4],[.3,.4]))
        with self.assertRaises(ValueError):
            decide([.3,.4],[.1,float('nan')])

    def test_no_reinitialization(self):
        from probe_guard import split_clips
        def clip(start):
            return dict(times=np.array([start,start+.1]),tcp=np.zeros((11,3)),
                        frames=[start,start+.1],indices=np.array([0,10]),frame_ids=np.array([0,1]))
        _,second=split_clips(clip(0),clip(.1))
        self.assertEqual(second['frames'],[.2])
        self.assertEqual(len(second['tcp']),21)
        self.assertEqual(second['indices'].tolist(),[20])


class SidePush(unittest.TestCase):
    def test_symmetric_and_bounded(self):
        from visual_push import lateral
        w=dict(boxes_m=[[-.03,-.12,0,.03,.02,.04],[-.1,.02,0,.1,.07,.04]])
        def path(dx):
            return lateral(dict(origin=[0.,0.],goal=[dx,.12]),w)
        self.assertIsNone(path(.009))
        a,b=[path(x)['waypoints'] for x in (.02,-.02)]
        self.assertEqual(sum(p['steps'] for p in a),6750)
        self.assertLess(a[1]['target'][0],a[2]['target'][0])
        self.assertLess(a[2]['target'][0],0)
        for x,y in zip(a,b):
            self.assertAlmostEqual(x['target'][0],-y['target'][0])
            self.assertEqual(x['target'][1:],y['target'][1:])

    def test_reobserve_without_reestimating_goal(self):
        from unittest.mock import patch
        from visual_push import initial,split
        models=[dict(world=dict(boxes_m=[[-.03,-.12,0,.03,.02,.04]]))]
        prev=dict(goal=[0.,.14],heading=0.)
        with patch('visual_push.measure',return_value=(np.array([.01,.03]),.1)) as measure, \
                patch('visual_push.predict',return_value=np.zeros(3)):
            plan=initial(models,{},previous=prev)
        measure.assert_called_once()
        self.assertEqual(plan['goal'],prev['goal'])
        self.assertAlmostEqual(plan['selected']['predictions'][0][2],.1)
        self.assertEqual(split(plan)[0]['waypoints'][0]['steps'],650)
