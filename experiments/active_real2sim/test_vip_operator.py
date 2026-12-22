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
