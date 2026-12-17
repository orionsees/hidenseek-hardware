# Hide and Seek on MuJoCo 4

The environments and pretrained policies from
[Emergent Tool Use From Multi-Agent Autocurricula](https://arxiv.org/abs/1909.07528)
(OpenAI, ICLR 2020), ported from MuJoCo 1.50 + mujoco-py + TensorFlow 1 to
**MuJoCo 4.1 + Python 3.12 + PyTorch**. No Docker, no MuJoCo license key.

## Setup

Needs [uv](https://docs.astral.sh/uv/). This creates `.venv/` in the repo with the exact locked versions:

```bash
uv sync
```

## Layout

```
pyproject.toml, uv.lock               uv workspace: the two packages below + pinned deps
mujoco-worldgen/                      world generation + MuJoCo 4 shim (mujoco_worldgen.mjsim, gym_compat)
multi-agent-emergence-environments/
    mae_envs/                         hide-and-seek environments, wrappers, viewer
    ma_policy/                        PyTorch inference for the pretrained policies
    examples/                         environment .jsonnet files + pretrained .npz policies
    bin/examine.py                    viewer: drive an env by hand or watch a policy
scripts/evaluate_policy.py            headless check: policy return vs value head vs random
tests/                                pytest suite (envs, MuJoCo-4 mechanics, policies)
docs/                                 the paper (not tracked)
```

## Run

From `multi-agent-emergence-environments/`:

```bash
# watch a pretrained policy
uv run bin/examine.py examples/hide_and_seek_quadrant.jsonnet examples/hide_and_seek_quadrant.npz

# one of the emergence phases from the paper (a_chasing, b_forts, c_ramps, d_ramp_defense, e_box_surfing)
uv run bin/examine.py examples/hide_and_seek_full.jsonnet examples/hide_and_seek_policy_phases/c_ramps.npz

# drive an environment by hand (no policy)
uv run bin/examine.py examples/hide_and_seek_quadrant.jsonnet
```

The viewer keeps one window and plays in real time. Keys: N/P next/previous seed. When driving by
hand: G/B action type, Y/U agent, J/K action index, A/Z change value.

Policy and environment pairs:

| Policy (`examples/`) | Environment (`examples/`) |
|---|---|
| `hide_and_seek_quadrant.npz`, `hide_and_seek_quadrant_physics_exploits.npz` | `hide_and_seek_quadrant.jsonnet` |
| `hide_and_seek_full.npz`, `hide_and_seek_policy_phases/*.npz` | `hide_and_seek_full.jsonnet` |
| `blueprint.npz`, `lock_and_return.npz`, `sequential_lock.npz`, `shelter.npz` | the `.jsonnet` with the same name |

## Using it from Python

```python
from mujoco_worldgen.util.envs.flexible_load import load_env
from ma_policy.load_policy import load_policy

ex = 'multi-agent-emergence-environments/examples/'
env = load_env(ex + 'hide_and_seek_quadrant.jsonnet')
obs = env.reset()
policy = load_policy(ex + 'hide_and_seek_quadrant.npz', env=env)

done = False
while not done:
    action, info = policy.act(obs)        # info['vpred']: value estimate per agent
    obs, reward, done, info = env.step(action)
policy.reset()                            # clear the LSTM state between episodes
```

## Check it works

```bash
uv run pytest -m "not slow"     # ~5 s: every env steps, grab/lock/rays behave, all 12 policies load
uv run pytest                   # + a 10-episode quadrant rollout scored against the value head
uv run scripts/evaluate_policy.py hide_and_seek_full hide_and_seek_policy_phases/c_ramps --episodes 20
```

## How the port works

- `mujoco_worldgen/mjsim.py` provides the mujoco_py 1.50 API used by the code
  (`MjSim`, `sim.model.body_name2id`, `sim.data.get_site_xpos`, `MjViewer`, ...) on top of the
  official `mujoco` bindings.
- `mujoco_worldgen/gym_compat` keeps the old gym API (`reset() -> obs`, 4-tuple `step`), which
  every wrapper here relies on.
- Behavior changes between MuJoCo 1.50 and 4.x that were corrected, each checked against the
  original `libmujoco150`:
  - `mj_ray`'s `flg_static` now also skips walls, so rays use `flg_static=True`. Lidar and
    line of sight match 1.50 on 600 of 600 rays.
  - The sign of the weld offset is flipped, so grab negates it. Boxes are held at the grab
    offset again.
  - `eq_active` moved from the model to the data, and weld `eq_data` grew from 7 to 12 columns.
    The shim handles both.
- Physics is close to 1.50 but not identical. Starting from the same state, over 300 steps,
  agents and boxes end within 1-5 cm of where 1.50 puts them. Ramps (meshes) drift the most:
  up to 0.44 m over 1.8 m of travel.
- `ma_policy` is an inference-only PyTorch module (`MAPolicy`, an `nn.Module`). Its parameters
  keep the original TF variable names. Policy files are unpickled with an allow-list, so loading
  one cannot run arbitrary code. On the quadrant env, the ported policy gets the hiders +39.8 per
  episode (20 episodes). Its value head predicted +38.1, and random actions get -10.1.

The MuJoCo 1.50 / Docker version of this project is on the `main` branch.
