import unittest

from m24_audit import evaluate


def trace(task, outcomes):
    def row(event, attempt, **fields):
        return dict(lifecycle=dict(event=event, attempt=attempt, time_s=0.,
                                   frame=0, protocol="main", **fields))
    rows = [row("session", 0, fixture="m24.1", seed=24, task=task),
            row("end_exploration", 0, reason="drop")]
    for i, (x, reason) in enumerate(outcomes, 1):
        rows.extend([row("reset", i-1, next_attempt=i, wall_s=.1),
                     row("deploy", i, binding={"policy": str(i)})])
        if reason:
            rows.append(row("end_attempt", i, reason=reason,
                            object_xyz_m=[x, .12, .02], object_quat_wxyz=[1, 0, 0, 0]))
    return rows


class AuditTest(unittest.TestCase):
    def test_inclusive_projection_boundaries(self):
        # T area .0175 m². Horizontal shift loses .20*x for pose;
        # region clips only the .05 m high crossbar beyond .02 m clearance.
        for task, x, threshold in [('pose', .0175/1.8, .8), ('region', .0375, .95)]:
            attempts = evaluate(trace(task, [(x, 'stopped'), (x+1e-6, 'stopped')]), 2)['attempts']
            self.assertAlmostEqual(attempts[0]['score'], threshold)
            self.assertEqual([a['success'] for a in attempts], [True, False])

    def test_abort_retry_and_interrupted_third_attempt(self):
        rows = trace('pose', [(0, 'aborted'), (0, 'stopped'), (0, None)])
        rows.append(dict(seq=5, event="request", data='{"op":"trajectory"}'))
        rows.append(dict(seq=5, event="execution", data=dict(time_s=.035)))
        report = evaluate(rows, 1)
        self.assertEqual((report['first_success_rate'], report['success_at_k'],
                          report['first_success_attempt']), (0, 0, 2))
        self.assertEqual(evaluate(rows, 2)['success_at_k'], 1)
        self.assertEqual(report['exploration']['reason'], 'drop')
        self.assertEqual([a['reason'] for a in report['attempts']],
                         ['aborted', 'stopped', 'incomplete'])
        self.assertEqual(report['deployment_s'], .035)
        self.assertAlmostEqual(report['reset_wall_s'], .3)

    def test_external_anchor_covers_method_artifacts_and_trace(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from m24_audit import verify
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = root / 'target'
            rows = trace('region', [(0,'stopped')])
            binding = dict(policy="1", tools="tools", permissions="permissions",
                           world="none", weights="none", feedback="closed_loop")
            rows[3]["lifecycle"]["binding"] = binding
            rows[3:3] = [dict(seq=seq, event=event, data=data) for seq in (0, 1)
                         for event, data in [("request", '{"op":"sense"}'),
                                             ("response", {"encoder": {}})]]
            files = {name:root/name for name in ("1", "tools", "permissions")}
            for name, path in files.items():
                path.write_bytes(name.encode())
            artifact = files["1"]
            digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            manifest = root / 'ledger'
            costs = dict(simulation_steps=0, selection_wall_s=0., program_wall_s=.1,
                         development_wall_s=.2, total_wall_s=.3)
            entry = dict(attempt=1, artifacts={k:digest(p) for k,p in files.items()},
                         costs=costs, observation_seqs=[0, 1])

            def collect(**changes):
                audit.write_text('\n'.join(map(json.dumps, rows)))
                manifest.write_text(json.dumps(dict(target_sha256=digest(audit),
                    code_revision="v1", method=[dict(entry, **changes)])))
                return verify(audit, manifest, digest(manifest), files, 1)

            # Re-anchor every mutation to exercise collection, not digest failure.
            for seqs in ([], [0], [False, 1], [0, 1, 1], [0, 2]):
                with self.subTest(seqs=seqs), self.assertRaisesRegex(ValueError, "observations"):
                    collect(observation_seqs=seqs)
            for key in ("policy", "tools", "permissions"):
                binding[key] = "none"
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "binding"):
                    collect()
                binding[key] = "1" if key == "policy" else key
            for bad in (dict(simulation_steps=0), dict(costs, total_wall_s=.01),
                        dict(costs, program_wall_s=False), dict(costs, selection_wall_s=-1)):
                with self.subTest(costs=bad), self.assertRaisesRegex(ValueError, "costs"):
                    collect(costs=bad)
            with self.assertRaisesRegex(ValueError, "simulation evidence"):
                collect(costs=dict(costs, simulation_steps=1))
            with self.assertRaisesRegex(ValueError, "missing bound artifacts"):
                collect(artifacts={})
            frozen = digest(artifact)
            binding["policy"] = frozen
            files[frozen] = artifact
            artifact.write_bytes(b"substitute")
            with self.assertRaisesRegex(ValueError, "frozen ID"):
                collect(artifacts={k:digest(p) for k,p in files.items()})
            binding["policy"] = "1"
            del files[frozen]
            artifact.write_bytes(b"1")
            self.assertEqual(collect()['success_at_k'], 1)
            anchor = digest(manifest)
            artifact.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify(audit, manifest, anchor, files, 1)
            artifact.unlink()
            with self.assertRaises(OSError):
                verify(audit, manifest, anchor, files, 1)
            manifest.write_text('{}')
            with self.assertRaises(ValueError):
                verify(audit, manifest, anchor, {}, 1)

    def test_scored_success_is_invisible_to_retrying_client(self):
        import io
        import json
        from m21_server import serve
        from m24_life import Lifecycle
        from m24_life_demo import example
        from station import Station
        from test_m24_life import Device

        device = Device()
        private, public = io.StringIO(), io.StringIO()

        def event(row):
            row.update(time_s=device.tick/1000, frame=device.tick)
            if row["event"] == "end_attempt":
                row.update(object_xyz_m=[0,.12,.02], object_quat_wxyz=[1,0,0,0])
            private.write(json.dumps(dict(lifecycle=row)) + '\n')

        life = Lifecycle(Station(device, device.motion), device.reset, lambda: None, event)
        serve(device, map(json.dumps, example()), public, private, extensions=life.extensions())
        replies = list(map(json.loads, public.getvalue().splitlines()))
        self.assertEqual(replies[5], {"phase":"rework"})
        self.assertEqual(replies[7], {"phase":"deployment", "attempt":2})
        attempts = evaluate(map(json.loads, private.getvalue().splitlines()), 2)["attempts"]
        self.assertEqual([a["success"] for a in attempts], [True, True])

    def test_interruption_inside_last_json_record(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from m24_audit import replay
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cut'
            data = ('\n'.join(map(json.dumps, trace('pose', [(0,None)]))) + '\n{"seq":').encode()
            path.write_bytes(data)
            report = replay(path, hashlib.sha256(data).hexdigest(), 2)
            self.assertTrue(report['partial_last_record'])
            self.assertEqual(report['attempts'][0]['reason'], 'incomplete')
