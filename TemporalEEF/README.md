# TemporalEEF

**Base harness** [GPT_6_Astra_Direct_EEF](https://github.com/RoboProbe/RoboProbe) | **Upstream project** [RoboProbe](https://github.com/RoboProbe/RoboProbe) | **Robot** ARX X5

TemporalEEF is an evaluation-only adapter for RoboDojo. A single `gpt-6.2-astra` conversation runs at medium reasoning effort for each episode. The model calls `move_eef` with absolute world-frame grasp-point targets. The Direct EEF planner converts those targets to joint controls.

The adapter adds predicted depth, robot measurements and release feedback (T2) to the Inspect EEF observation. The environment client runs the model, depth estimator and planner. The policy server handles the WebSocket connection.

## Installation

Run the commands from the XPolicyLab root at `$ROBODOJO_ROOT/XPolicyLab`. Place the adapter in `policy/TemporalEEF` alongside `policy/GPT_6_Astra_Direct_EEF`. RoboDojo needs its Isaac environment, robot assets and Cartesian planner. The debug client reads `$ROBODOJO_ROOT/env_cfg/arx_x5.yml`.

Set `EVAL_PY` to the RoboDojo interpreter and `SERVER_PY` to the policy server interpreter. Both may use the same environment. Keep PyTorch and torchvision compatible with Isaac.

```bash
export ROBODOJO_ROOT=/path/to/RoboDojo
export EVAL_PY=/path/to/robodojo-env/bin/python
export SERVER_PY=/path/to/policy-env/bin/python

bash policy/TemporalEEF/install.sh "$SERVER_PY"
bash policy/TemporalEEF/install.sh "$EVAL_PY"
"$EVAL_PY" -m pip install 'transformers==4.57.6' safetensors
export TEMPORAL_EEF_DEPTHPRO_CHECKPOINT="$HOME/.local/share/temporal_eef/depthpro"
"$EVAL_PY" -m XPolicyLab.policy.TemporalEEF.vision.download "$TEMPORAL_EEF_DEPTHPRO_CHECKPOINT"
```

The downloader verifies the SHA-256 hashes of the configuration, image processor and weights from the pinned [Depth Pro revision](https://huggingface.co/apple/DepthPro-hf/tree/de816c8ce7168afcb231f96d501d72b869d0beda). Apple's terms apply to the checkpoint.

### Coding runtime

Install Codex CLI `0.153.4` and its matching `codex-code-mode-host` on the evaluation machine. The platform npm package includes both.

```bash
npm install --prefix "$HOME/.local/share/temporal_eef/tools" @openai/codex@0.153.4
mode_host="$(find "$HOME/.local/share/temporal_eef/tools/node_modules" -type f -name codex-code-mode-host -print -quit)"
test -n "$mode_host" && export TEMPORAL_EEF_CODEX="$(dirname "$mode_host")/codex"
"$TEMPORAL_EEF_CODEX" --version
```

Use a separate Python environment outside RoboDojo and XPolicyLab for the coding tools.

```bash
python3 -m venv "$HOME/.local/share/temporal_eef/coding-env"
export TEMPORAL_EEF_PYTHON="$HOME/.local/share/temporal_eef/coding-env/bin/python"
"$TEMPORAL_EEF_PYTHON" -m pip install numpy Pillow
"$EVAL_PY" -m XPolicyLab.policy.TemporalEEF.session.preflight
```

Preflight checks scratch writes, read-only observation files and restrictions on network and private-file access. It starts no model turns. Simulator evaluation requires a Codex login with access to the model. Keep credentials outside the coding environment and repository.

## Data Processing

This adapter consumes live observations. It has no dataset conversion step or `process_data.sh` entry.

## Training

The adapter uses pretrained models and has no `train.sh` entry. The policy server loads no VLA checkpoint. The evaluation client loads Depth Pro separately.

## Evaluation

Use the standard XPolicyLab entry point for one environment per process.

```bash
bash policy/TemporalEEF/eval.sh \
  RoboDojo insert_tubes no-checkpoint arx_x5 joint 0 0 0 "$SERVER_PY" "$EVAL_PY"
```

Use `arx_x5` for `env_cfg_type` and `joint` for `action_type`. The model specifies EEF targets and RoboDojo receives joint paths. Use `no-checkpoint` for `ckpt_name`. Arguments 6 through 10 select the seed, policy GPU, environment GPU, policy interpreter and evaluation interpreter.

### Offline checks

The debug client holds the measured joint positions for 20 steps without a simulator, model account or depth weights. Set `DEBUG_OBS_ENCODED=1` to exercise compressed camera buffers.

```bash
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash policy/TemporalEEF/eval.sh \
  RoboDojo insert_tubes no-checkpoint arx_x5 joint 0 0 0 "$SERVER_PY" "$EVAL_PY"
```

## Configuration

The adapter uses the standard WebSocket settings in `deploy.yml` with `eval_batch: false`. Set the following environment variables before evaluation.

| Variable | Role |
| --- | --- |
| `TEMPORAL_EEF_DEPTHPRO_CHECKPOINT` | Local directory containing the verified Depth Pro files. |
| `TEMPORAL_EEF_DEPTHPRO_DEVICE` | Depth inference device in the evaluation process. Defaults to `cuda:0`. |
| `TEMPORAL_EEF_PYTHON` | Python interpreter for the coding tools. |
| `TEMPORAL_EEF_CODEX` | Native Codex executable alongside the matching code-mode host. |
| `TEMPORAL_EEF_NODE` | Optional absolute path to a standalone Node executable. |
| `TEMPORAL_EEF_AUTH_FILE` | Optional login file. Defaults to `$CODEX_HOME/auth.json` or `~/.codex/auth.json`. |

## Notes

- Release feedback is always active. When either gripper opening increases by at least 0.15 between observations, the model receives a reminder to check object placement in the camera views.
- RoboDojo executes up to 20 controls per motion and discards the remaining path. The next observation reports the measured state, arrival error and remaining step budget. The policy imposes no decision-count limit.
- The model receives the task instruction, the task recipe when available, head and wrist RGB views, camera calibration and colorized depth estimates. Depth Pro estimates its own field of view.
- The controller target and measured finger positions are separate readings. Contact and wrist force readings provide additional context. A closed target alone does not establish a grasp.
- Each episode has read-only observation files and writable scratch space. The actor receives no raw depth arrays, object poses or evaluator state.
- The robot measurement code carries an [MIT notice](telemetry/LICENSE). See the [XPolicyLab adapter documentation](https://github.com/XPolicyLab/XPolicyLab/blob/6baccd57ff958570d0db1588370289ee36c8bb70/policy/GPT_6_Astra_Direct_EEF/README.md) for planner conventions.
