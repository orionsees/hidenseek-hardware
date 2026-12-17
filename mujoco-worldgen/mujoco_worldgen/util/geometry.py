import numpy as np
from mujoco_worldgen import mjsim
import mujoco
from math import sqrt


def raycast(sim, geom1_id=None, geom2_id=None, pt1=None, pt2=None, geom_group=None):
    '''
        Given a mujoco sim, from a geom to a geom, point to a point
        Args:
            sim: Mujoco sim object
            geom1 (int), id of geom ray originates from
            geom2 (int), id of geom ray points to
            p1 (np.ndarray[3]): 3D point ray originates from
            p2 (np.ndarray[3]): 3D point ray points to
            geom_group: one-hot list determining which of the five geom groups
                        should be visible to the raycast (a 6th group, new in MuJoCo 2,
                        is invisible unless given)
    '''
    assert (geom1_id is None) != (pt1 is None), "geom1_id or p1 must be specified"
    assert (geom2_id is None) != (pt2 is None), "geom2_id or p2 must be specified"
    if geom1_id is not None:
        pt1 = sim.data.geom_xpos[geom1_id]
        body1 = sim.model.geom_bodyid[geom1_id]
    else:
        # Don't exclude any bodies if we originate ray from a point (-1 = no body)
        body1 = -1
    if geom2_id is not None:
        pt2 = sim.data.geom_xpos[geom2_id]

    ray_direction = np.array(pt2 - pt1, dtype=np.float64)
    ray_direction /= sqrt(ray_direction[0] ** 2 + ray_direction[1] ** 2 + ray_direction[2] ** 2)

    if geom_group is not None:
        geom_group = np.array(geom_group).astype(np.uint8)
    else:
        geom_group = np.array([1, 1, 1, 1, 1]).astype(np.uint8)  # This is the default geom group
    # MuJoCo 1.50 had 5 geom groups, MuJoCo >= 2 has 6 (mjNGROUP). Group 5 did not exist
    # before, so it is kept invisible to the ray to preserve the original behavior.
    if geom_group.shape[0] < mujoco.mjNGROUP:
        geom_group = np.concatenate(
            [geom_group, np.zeros(mujoco.mjNGROUP - geom_group.shape[0], dtype=np.uint8)])

    geom_id = np.full(1, -1, dtype=np.int32)
    dist = mjsim.mj_ray(sim.model,
                        sim.data,
                        np.asarray(pt1, dtype=np.float64),
                        ray_direction,
                        geom_group,
                        # flg_static: the original code passed 0, but in MuJoCo 1.50 that only
                        # skipped geoms attached directly to the world body. MuJoCo >= 2 skips every
                        # geom welded to the world, which includes all walls here. True reproduces
                        # the 1.50 results (verified identical on 600 rays against libmujoco150).
                        True,
                        body1,  # Bodyid to exclude
                        geom_id)
    collision_geom = int(geom_id[0]) if geom_id[0] != -1 else None
    return dist, collision_geom
