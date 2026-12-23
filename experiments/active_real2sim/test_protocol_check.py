"""Regression cases for integrated runs, independent of the station and worker."""
import unittest

from acceptance import INSTRUCTIONS, commands
from acceptance_check import Protocol, check_samples
from m34 import digest
from m36 import TASK


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.p = Protocol({'sha256':'fixture'})
        self.event = self.p.observe
        self.event('preflight', dict(passed=True, mode='trial'))
        self.event('versions', dict(local='abc',radar='abc'))
        self.event('instructions', TASK.split('Report limitations')[0] + INSTRUCTIONS)

    def call(self, name, **args):
        self.event('tool', dict(threadId='t',turnId='a',callId=str(len(self.p.calls)),
                                tool=name,arguments=args))

    def test_blind_boundary(self):
        for name in ('reveal','plan','python_step','deploy'):
            with self.assertRaises(ValueError):
                self.call(name)
        self.call('view')
        self.event('request',dict(op='sense'))
        with self.assertRaisesRegex(ValueError,'sensor channel'):
            self.event('reply',dict(task='pose'))

    def test_no_hidden_feedback_in_trajectory(self):
        packet = dict(time_s=0, joint_rad=[],world_T_tcp=[])
        samples = dict(top=[], wrist=[], encoder=[packet])
        check_samples(samples, True)
        packet['success'] = True
        with self.assertRaisesRegex(ValueError,'sensor field'):
            check_samples(samples, True)

    def test_freeze_must_precede_reveal_request(self):
        self.p.probes = 2
        self.call('reveal')
        with self.assertRaisesRegex(ValueError,'order'):
            self.event('request',dict(op='end_exploration'))

    def deploy(self):
        self.p.phase = 'develop'
        for x in (.1,.2):
            self.call('plan',start=[x,0],end=[0,0],origin=[0,0],reason='test')
            self.event('acceptance',dict(tool='plan'))
        self.call('deploy')
        return dict(op='deploy',world=digest(self.p.frozen),weights='none',
                    policy=digest(commands([.2,0],[0,0])),feedback='closed_loop',
                    tools=digest('station L1 v1'),
                    permissions=digest('two fixed L1 commands, then sense'))

    def test_reject_rehashed_permission_change(self):
        binding = self.deploy()
        binding['permissions'] = digest('unlimited sense')
        with self.assertRaisesRegex(ValueError,'authorized'):
            self.event('request',binding)

    def test_reject_superseded_plan(self):
        binding = self.deploy()
        binding['policy'] = digest(commands([.1,0],[0,0]))
        with self.assertRaisesRegex(ValueError,'authorized'):
            self.event('request',binding)

    def test_no_extra_observation_during_frozen_motion(self):
        self.event('request',self.deploy())
        self.event('reply',dict(phase='deployment',attempt=1))
        with self.assertRaisesRegex(ValueError,'authorized'):
            self.event('request',dict(op='sense'))

    def test_no_postfreeze_update(self):
        self.p.phase = 'develop'
        with self.assertRaisesRegex(ValueError,'unexpected'):
            self.event('update',{})


if __name__ == '__main__':
    unittest.main()
