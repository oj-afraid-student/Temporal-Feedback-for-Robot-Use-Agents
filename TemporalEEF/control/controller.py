from math import inf

from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.policy import EefAgentPolicy

from .episode import Episode, instructions
from .execution import CONTROL_CAP
from .feedback import Release


class TemporalControlPolicy(EefAgentPolicy):

    def __init__(self, *, action_spec, planner, observer, client):
        self.observer = observer
        super().__init__(
            planner=planner,
            action_spec=action_spec,
            client=client,
            env={'L4_INSPECT_KEEP_ALL_IMAGES': '1', 'L4_INSPECT_USE_RECIPE': '1'},
        )

    def audit_config(self):
        return {
            'policy': 'TemporalEEF',
            'model': 'gpt-6.2-astra',
            'effort': 'medium',
            'temporal': True,
            'release_feedback': True,
            'scene': {'init_seed': self._layout_id},
            'task': self._task_name,
            'actions': 'absolute world-frame move_eef',
            'max_decisions': None,
            'max_controls_per_motion': CONTROL_CAP,
            'full_history': True,
            'observations': 'three RGB, measured robot and camera state and RGB-predicted depth',
            'coding': 'native',
        }

    def reset(self):
        self._max_llm_calls = inf
        self._episode = Episode(Release(self._measured_gripper))
        super().reset()

    def confirm_executed(self, played):
        if self._episode.pending is not None:
            self._gripper_goals = self._episode.record_execution(played)
        super().confirm_executed(played)

    def _system_message(self):
        return instructions(self.observer.guide, self.action_spec.docs)

    def _state_block(self, observation):
        return super()._state_block(observation) + '\n\n' + self._episode.readings

    def _observation_message(self, observation):
        return self._episode.describe(
            observation, self.observer, super()._observation_message
        )

    def _handle_motion(self, name, arguments, observation):
        self._episode.require_idle()
        prior_goals = self._gripper_goals.copy()
        try:
            outcome = super()._handle_motion(name, arguments, observation)
        finally:
            # The planner latches targets before the simulator acknowledges them.
            self._gripper_goals = prior_goals
        return self._episode.offer(outcome, prior_goals)
