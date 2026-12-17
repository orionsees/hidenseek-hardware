"""Game mechanics that depend on MuJoCo semantics which changed between 1.50 and 4.x."""
import numpy as np
import pytest

from conftest import make_env
from mujoco_worldgen.util.geometry import raycast


@pytest.fixture(scope='module')
def env():
    return make_env('hide_and_seek_quadrant')


def _teleport(sim, body, target_xy, jx, jy):
    cur = sim.data.body_xpos[sim.model.body_name2id(body)][:2].copy()
    for joint, delta in ((jx, target_xy[0] - cur[0]), (jy, target_xy[1] - cur[1])):
        sim.data.set_joint_qpos(joint, sim.data.get_joint_qpos(joint) + delta)


def _act(move_x=5, pull=0, glue=0):
    a = {'action_movement': np.full((4, 3), 5, dtype=int),
         'action_pull': np.zeros(4, int), 'action_glueall': np.zeros(4, int)}
    a['action_movement'][0, 0], a['action_pull'][0], a['action_glueall'][0] = move_x, pull, glue
    return a


def _pos(sim, body):
    return sim.data.body_xpos[sim.model.body_name2id(body)][:2].copy()


def _box_next_to_agent(env, seed=3):
    """Agent 0 at an open spot, facing box 0 that is 0.45 m in front of it."""
    env.seed(seed)
    env.reset()
    sim = env.unwrapped.sim
    box_xy = np.array([4.5, 1.5])
    _teleport(sim, 'moveable_box0', box_xy, 'moveable_box0:slide0', 'moveable_box0:slide1')
    _teleport(sim, 'agent0:particle', box_xy - [0.45, 0], 'agent0:tx', 'agent0:ty')
    sim.data.set_joint_qpos('agent0:rz', np.pi / 2)  # an agent's front is rz - pi/2
    sim.data.qvel[:] = 0
    sim.forward()
    return sim


def _run(env, pull=0, glue=0, move_x=5, steps=15):
    sim = _box_next_to_agent(env)
    for _ in range(3):  # engage grab / lock while standing still
        env.step(_act(5, pull, glue))
    a0, b0 = _pos(sim, 'agent0:particle'), _pos(sim, 'moveable_box0')
    for _ in range(steps):
        env.step(_act(move_x, pull, glue))
    return _pos(sim, 'agent0:particle') - a0, _pos(sim, 'moveable_box0') - b0, sim


def test_grab_keeps_box_at_grab_offset(env):
    # MuJoCo >= 2 flipped the sign of the weld offset (manipulation.py negates it)
    agent_moved, box_moved, sim = _run(env, pull=1, move_x=0)
    assert np.linalg.norm(agent_moved) > 0.3, 'agent should walk away'
    np.testing.assert_allclose(box_moved, agent_moved, atol=0.02)
    gap = np.linalg.norm(_pos(sim, 'moveable_box0') - _pos(sim, 'agent0:particle'))
    assert gap == pytest.approx(0.45, abs=0.02)


def test_box_stays_without_grab(env):
    agent_moved, box_moved, _ = _run(env, pull=0, move_x=0)
    assert np.linalg.norm(agent_moved) > 0.3
    assert np.linalg.norm(box_moved) < 0.01


def test_locked_box_cannot_be_pushed(env):
    _, unlocked, _ = _run(env, glue=0, move_x=10)
    _, locked, _ = _run(env, glue=1, move_x=10)
    assert np.linalg.norm(unlocked) > 0.3
    assert np.linalg.norm(locked) < 0.02


def test_rays_hit_walls(env):
    # mj_ray's flg_static changed meaning: with the 1.50 flag value, rays went through walls
    env.seed(0)
    env.reset()
    sim = env.unwrapped.sim
    agent_geom = sim.model.geom_name2id('agent0:agent')
    start = sim.data.geom_xpos[agent_geom]
    hits = []
    for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        target = start + 30 * np.array([np.cos(angle), np.sin(angle), 0])
        dist, geom = raycast(sim, geom1_id=agent_geom, pt2=target)
        assert geom is not None and dist < 10, 'every ray must stop inside the arena'
        hits.append(sim.model.geom_id2name(geom) or '')
    assert any(name.startswith('wall') for name in hits)
