import unittest

import m51_search as search


class Search(unittest.TestCase):
    def test_visible_edge_and_workspace_limit_contact_grid(self):
        world = dict(origin_m=[.1, 0, 0], boxes_m=[[-.05, -.04, 0, .05, .04, .05]])
        options = dict(offsets=(0., -.55, .55), motions=[(1, .032)])
        grid = search.candidates(world, [[0, -.2, .024], [.11, .2, .4]], **options)
        self.assertEqual(len(grid), 2)
        self.assertAlmostEqual(grid[0][-1]["points"][-1]["target"][0], .1)
        self.assertLess(grid[1][-1]["points"][-1]["target"][0], .1)
        world["origin_m"][1] = -.19
        self.assertEqual(search.candidates(world, [[0, -.2, .024], [.11, .2, .4]], **options), [])

    def test_selection_charges_rejections_and_supports_custom_goal(self):
        rows = [dict(failure="unsafe", wall_s=2),
                dict(sensitivity=4, disagreement=0, wall_s=1),
                dict(sensitivity=1, disagreement=2, wall_s=3)]
        self.assertEqual(search.choose(rows, "sensitivity")["index"], 1)
        self.assertEqual(search.choose(rows, "fixed")["index"], 1)
        self.assertEqual(search.choose(rows, "disagreement")["index"], 2)
        result = search.choose(rows, lambda r: -r["sensitivity"])
        self.assertEqual(result, dict(index=2, preview_s=6, failed=1))
        self.assertIsNone(search.choose(rows[:1], "random")["index"])

    def test_next_error_uses_member_selected_on_first_exposure(self):
        import numpy as np
        videos = {"base": np.array([[[.02]], [[.04]]]),
                  "other": np.array([[[.04]], [[.02]]])}
        result = search.evaluate(videos, np.array([[[.04]], [[.04]]]))
        self.assertEqual(result["selected"], "other")
        self.assertAlmostEqual(result["gain_m"], -.02)

    def test_deadline_rejects_before_execution(self):
        actions, = search.candidates(dict(origin_m=[0, 0, 0],
            boxes_m=[[-.05, -.04, 0, .05, .04, .05]]), [[-.3]*3, [.3]*3], motions=[(1, .032)])
        row, videos = search.preview({}, {"frame": 0}, actions, None, deadline=5500)
        self.assertEqual(row["failure"], "deadline")
        self.assertIsNone(videos)
        self.assertGreaterEqual(row["wall_s"], 0)

    def test_refused_packet_is_logged_without_retry(self):
        import io
        from target_client import TargetClient
        requests = io.StringIO()
        client = TargetClient(io.StringIO('{"ok":false}\n'), requests)
        result = {}
        with self.assertRaises(ValueError):
            search.execute(client, [dict(op="trajectory", points=[dict(frame=100)])], result)
        self.assertEqual(len(requests.getvalue().splitlines()), 1)
        self.assertFalse(result["replies"][0]["ok"])

    def test_direction_and_travel_are_search_variables(self):
        world = dict(origin_m=[0, 0, 0], boxes_m=[[-.05, -.04, 0, .05, .04, .05]])
        grid = search.candidates(world, [[-.3]*3, [.3]*3], (0,),
                                 motions=[(1, .032), (0, .02), (-1, .025)])
        ends = [a[-1]["points"][-1]["target"][:2] for a in grid]
        import numpy as np
        np.testing.assert_allclose(ends, [[0, -.008], [-.03, 0], [0, .015]])

    def test_empty_custom_generator_stops_at_reset(self):
        result = search.search({}, {"frame": 0}, [], None, "fixed")
        self.assertIsNone(result[0]["index"])
        self.assertEqual(result[0]["preview_s"], 0)

    def test_system0_accepts_only_native_numbers(self):
        world = dict(origin_m=[0, 0, 0], boxes_m=[[-.05, -.04, 0, .05, .04, .05]])
        for actions in search.candidates(world, [[-.3]*3, [.3]*3]):
            for packet in actions:
                for point in packet["points"]:
                    self.assertTrue(all(type(x) in (float, int) for x in point["target"]))

    def test_custom_path_cannot_append_unchecked_motion(self):
        world = dict(origin_m=[0, 0, 0], boxes_m=[[-.05, -.04, 0, .05, .04, .05]])
        actions = search.candidates(world, [[-.3]*3, [.3]*3])[0]
        actions.append(dict(op="trajectory", level="L0", points=[dict(frame=5700, target=[0]*7)]))
        row, _ = search.preview({}, {"frame": 0}, actions, None, deadline=6000)
        self.assertIn("contact", row["failure"])


class Comparison(unittest.TestCase):
    def test_one_success_cannot_mask_failed_arms(self):
        from unittest.mock import patch
        import m51_search_check as check
        with patch.object(check, "run", side_effect=[False, False, True, False]) as run:
            with self.assertRaises(SystemExit):
                check.compare(None, [])
            self.assertEqual(run.call_count, 4)
        with patch.object(check, "run", return_value=True):
            check.compare(None, ["fixed"])
