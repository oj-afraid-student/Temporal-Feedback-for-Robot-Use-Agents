import os
from contextlib import ExitStack
from dataclasses import replace
from functools import partial

from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import deploy as eef
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect import deploy as runner
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.docs import eef_docs_from_joint_docs

from .control.controller import TemporalControlPolicy


def eval_one_episode(TASK_ENV, model_client):
    if os.environ.get('EVAL_ENV_TYPE') == 'debug':
        from XPolicyLab.policy.demo_policy.deploy import (
            eval_one_episode as debug_episode,
        )

        return debug_episode(TASK_ENV, model_client)

    with ExitStack() as resources:
        policy_factory = partial(_build_policy, resources)
        return runner.eval_one_episode(
            TASK_ENV, model_client, policy_factory=policy_factory
        )


def eval_one_episode_batch(TASK_ENV, model_client):
    if int(getattr(TASK_ENV, 'num_envs', 1) or 1) != 1:
        raise ValueError('TemporalEEF expects one RoboDojo environment per conversation.')
    return eval_one_episode(TASK_ENV, model_client)


def _build_policy(resources, *, action_spec, env, task_env):
    from .session import DecisionSession
    from .vision import SensorFusion

    observer = SensorFusion(task_env)
    resources.callback(observer.close)
    client = resources.enter_context(DecisionSession())
    planner = eef._planner(task_env)
    eef_docs = eef_docs_from_joint_docs(action_spec.docs)
    return TemporalControlPolicy(
        action_spec=replace(action_spec, docs=eef_docs),
        planner=planner,
        observer=observer,
        client=client,
    )
