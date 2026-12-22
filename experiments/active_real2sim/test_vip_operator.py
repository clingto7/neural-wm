import unittest
from vip_host import command,check_start,MODEL
from vip_protocol import public


class BoundaryTests(unittest.TestCase):
    def test_require_dynamic_only(self):
        r = dict(thread={"ephemeral":True},model=MODEL)
        with self.assertRaises(RuntimeError):
            check_start(r)
        check_start(dict(r,isolatedDynamicTools=True))

    def test_reject_other_capabilities_and_replays(self):
        args = dict(seq=1,value=2,reason="probe")
        p = dict(tool="push",arguments=args)
        self.assertEqual(command(p,1),[1,"push",2])
        for bad in (dict(p,tool="read"),dict(p,namespace="os"),
                    dict(p,arguments=dict(args,file="score.json")),
                    *[dict(p,arguments=dict(args,value=v)) for v in (True,48,-1,"1",None,{})]):
            with self.assertRaises(ValueError):
                command(bad,1)
        with self.assertRaises(ValueError):
            command(p,2)

    def test_private_fields_not_forwarded(self):
        x = dict(step=0,goal=[1,2,3],observed=[4,5,6],done=False)
        self.assertTrue(public(x))
        for bad in (dict(x,actual=[1,2,3]),dict(x,weight=0),dict(x,options=[["x"]*7]),
                    dict(x,observed=[0,0,float("nan")]),dict(x,ranking=[{"actual":1}])):
            self.assertFalse(public(bad))

    def test_numeric_output_before_serialization(self):
        import numpy as np
        from vip_loop import HYP
        a = np.array([[1.,2.,3.],[2.,4.,5.]])
        x = dict(step=0,goal=[1,2,3],observed=[4,5,6],done=False)
        self.assertTrue(public(dict(x,options=[[1,*a.mean(0).round(2).tolist(),*a.std(0).round(2).tolist()]])))
        self.assertTrue(public(dict(x,ranking=[[0,.1,*np.round(np.array(HYP[0][1])*1000,1).tolist()]])))

    def test_journal_edit_detected(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from vip_host import Journal
        from vip_trace import events
        with TemporaryDirectory() as d:
            path = Path(d)/"log"
            with path.open("x") as f:
                log = Journal(f)
                log.write("request",{"command":[0,"build",1]})
                log.write("result",{"step":0})
            self.assertEqual(len(list(events(path))),2)
            path.write_text(path.read_text().replace("build","other"))
            with self.assertRaises(ValueError):
                list(events(path))

    def test_only_command_crosses_boundary(self):
        p = dict(tool="push",arguments=dict(seq=1,value=2,reason="untrusted free text"))
        from vip_host import encode
        self.assertEqual(encode(command(p,1)),'[1,"push",2]')

    def test_deferred_identification_and_deploy(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import numpy as np
        from vip_operator import Operator
        from vip_live import pose7,actions
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"registration.json").write_text('{"footprint_iou":0.8,"proxy_iou":0.9}')
            stream = ['[0,"build",1]','[1,"identify",0]','[2,"train",1]','[3,"deploy",0]']
            with patch("builtins.input",side_effect=stream),patch("builtins.print") as output, \
                 patch("vip_operator.fit",return_value=np.arange(10.)), \
                 patch("vip_operator.learn",return_value=([7],None)), \
                 patch("vip_operator.deploy",return_value=(7,"ref")):
                trial = Operator()
                trial.pending.append(())
                chosen = trial.choose(list(range(10)),None,pose7([0,0,0]),[5,7,0],
                                      actions([.035,.055,.085,.115]),np.zeros(10),0,root)
                self.assertEqual(chosen,(7,"ref"))
                replies = [json.loads(c.args[0][4:]) for c in output.call_args_list]
                self.assertEqual(replies[-1]["policy"],[1,1,7])
                self.assertEqual(len(replies[1]["ranking"]),10)
                self.assertFalse(trial.pending)

    def test_check_wraps_yaw_and_preserves_prior_order(self):
        import numpy as np
        from vip_operator import residuals
        pred = np.array([[10.,40.,179.],[12.,45.,-174.]])
        obs = np.array([14.,44.,-179.])
        rows = residuals(obs,pred,[1,0])
        self.assertEqual(rows,[[1,2.,-1.,-5.],[0,4.,4.,2.]])
        self.assertTrue(public(dict(step=1,goal=[0]*3,observed=obs.tolist(),done=False,residuals=rows)))
        self.assertEqual(pred[0,2],179.)
        with self.assertRaises(ValueError):
            command(dict(tool="check",arguments=dict(seq=2,value=1,reason="test")),2)

    def test_shared_bias_not_just_inter_model_spread(self):
        import numpy as np
        from vip_forecast import metrics
        a = np.array([[10.,-1.,0.],[10.,1.,0.]])
        np.testing.assert_allclose(metrics(a,np.zeros(3)),[10.,1.,np.sqrt(101),10.])
        b = np.array([[8.,0.,0.],[-8.,0.,0.]])
        np.testing.assert_allclose(metrics(b,np.zeros(3)),[0.,8.,8.,0.])
