from dataclasses import dataclass, replace

import numpy as np

CONTROL_CAP = 20


@dataclass
class PendingMotion:
    planned_steps: int
    actions: tuple
    prior_gripper_goals: dict

    def reconcile(self, played):
        offered = len(self.actions)
        if type(played) is not int or not 0 <= played <= offered:
            raise ValueError(f'Invalid execution count {played!r} for {offered} controls')

        goals = self.prior_gripper_goals.copy()
        if played:
            state = self.actions[played - 1].data
            for arm in ('left', 'right'):
                value = np.asarray(state[f'{arm}_ee_joint_state'])
                if value.size != 1 or not np.isfinite(value.item()):
                    raise ValueError(f'Invalid {arm} jaw target at control {played}')
                goals[arm] = float(value.item())

        report = (
            f'move_eef planned={self.planned_steps} sent={offered} applied={played} '
            f'discarded={self.planned_steps - played}. '
            'Pose error is relative to the requested endpoint.'
        )
        return goals, report

    @classmethod
    def offer(cls, outcome, previous_goals):
        chunk = outcome.chunk
        if chunk is None:
            return outcome, None
        planned = len(chunk.actions)
        pending = cls(planned, tuple(chunk.actions[:CONTROL_CAP]), previous_goals)
        if planned <= CONTROL_CAP:
            return outcome, pending

        trace = dict(chunk.meta.get('trace', {}), executed_prefix_limit=CONTROL_CAP)
        batch = replace(chunk, actions=pending.actions, meta={**chunk.meta, 'trace': trace})
        message = (
            f'move_eef scheduled {CONTROL_CAP} of {planned} controls. '
            'Later arm and jaw commands expire. Check the next observation.'
        )
        return replace(outcome, chunk=batch, tool_result=message), pending
