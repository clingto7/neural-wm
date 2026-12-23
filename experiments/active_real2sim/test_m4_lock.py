import tempfile
from pathlib import Path
import unittest

from m4_lock import lock,verify,protocol


class LockTest(unittest.TestCase):
    def test_receipt(self):
        plan = protocol("rev",Path(__file__),"a",["b"])
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)/"run"
            tag = lock(d,plan)
            self.assertEqual(len(verify(d,tag,plan)),64)
            with self.assertRaises(FileExistsError):
                lock(d,plan)
            for k,v in (("primary","c"),("cases",4),("revision","other")):
                with self.assertRaises(ValueError):
                    verify(d,tag,dict(plan,**{k:v}))
            (d/"fixture").write_text("{}")
            with self.assertRaises(ValueError):
                verify(d,tag,plan)
