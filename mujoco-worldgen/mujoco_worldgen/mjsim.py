"""
Compatibility layer that provides the subset of the mujoco_py 1.50 API used by
mujoco_worldgen and mae_envs, implemented on top of the official `mujoco`
Python bindings (MuJoCo >= 4.x).

The goal is that the environment code keeps calling `sim.model.body_name2id`,
`sim.data.get_site_xpos`, `sim.model.eq_active`, ... unchanged, while the engine
underneath is a current MuJoCo.

Semantic differences to mujoco_py / MuJoCo 1.50 that are handled here:
  * `eq_active` moved from mjModel to mjData in MuJoCo 3.0. `model.eq_active`
    is forwarded to the data of the owning sim.
  * Weld `eq_data` grew from 7 numbers (relpos[3], relquat[4]) to 12 numbers
    (anchor[3], relpos[3], relquat[4], torquescale[1], flag[1]).
    `model.eq_data` returns a writable view of columns 3:10, i.e. the 1.50
    column layout. NOTE the sign convention of relpos changed: 1.50 stored
    R1^T (x1 - x2), MuJoCo >= 2 stores R1^T (x2 - x1). relquat (q1^-1 q2) is
    unchanged. Callers writing relpos must negate it (see GrabObjWrapper).
  * mujoco_py raised MujocoException on any engine warning. The official
    bindings only count warnings, so MjSim.step/forward compare the warning
    counters and raise MujocoException when one increased.
"""
import contextlib
import copy
import threading
import time
from collections import deque

import numpy as np
import mujoco


class MujocoException(Exception):
    pass


_ignore_warnings = threading.local()


@contextlib.contextmanager
def ignore_mujoco_warnings():
    '''Suppress raising MujocoException for engine warnings inside the block.'''
    prev = getattr(_ignore_warnings, 'value', False)
    _ignore_warnings.value = True
    try:
        yield
    finally:
        _ignore_warnings.value = prev


class const:
    '''Subset of mujoco_py.const used by this code base.'''
    EQ_CONNECT = int(mujoco.mjtEq.mjEQ_CONNECT)
    EQ_WELD = int(mujoco.mjtEq.mjEQ_WELD)
    EQ_JOINT = int(mujoco.mjtEq.mjEQ_JOINT)
    EQ_TENDON = int(mujoco.mjtEq.mjEQ_TENDON)
    GRID_TOPLEFT = int(mujoco.mjtGridPos.mjGRID_TOPLEFT)
    GRID_TOPRIGHT = int(mujoco.mjtGridPos.mjGRID_TOPRIGHT)
    GRID_BOTTOMLEFT = int(mujoco.mjtGridPos.mjGRID_BOTTOMLEFT)
    GRID_BOTTOMRIGHT = int(mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT)


# Object types that get name2id / id2name / <type>_names helpers, as in mujoco_py.
_NAMED_TYPES = {
    'body': (mujoco.mjtObj.mjOBJ_BODY, 'nbody'),
    'joint': (mujoco.mjtObj.mjOBJ_JOINT, 'njnt'),
    'geom': (mujoco.mjtObj.mjOBJ_GEOM, 'ngeom'),
    'site': (mujoco.mjtObj.mjOBJ_SITE, 'nsite'),
    'camera': (mujoco.mjtObj.mjOBJ_CAMERA, 'ncam'),
    'light': (mujoco.mjtObj.mjOBJ_LIGHT, 'nlight'),
    'mesh': (mujoco.mjtObj.mjOBJ_MESH, 'nmesh'),
    'material': (mujoco.mjtObj.mjOBJ_MATERIAL, 'nmat'),
    'texture': (mujoco.mjtObj.mjOBJ_TEXTURE, 'ntex'),
    'actuator': (mujoco.mjtObj.mjOBJ_ACTUATOR, 'nu'),
    'sensor': (mujoco.mjtObj.mjOBJ_SENSOR, 'nsensor'),
    'tendon': (mujoco.mjtObj.mjOBJ_TENDON, 'ntendon'),
    'equality': (mujoco.mjtObj.mjOBJ_EQUALITY, 'neq'),
    'mocap': (mujoco.mjtObj.mjOBJ_BODY, 'nbody'),
}

# Number of qpos / qvel entries per joint type (free, ball, slide, hinge).
_JNT_QPOS_SIZE = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4,
                  int(mujoco.mjtJoint.mjJNT_SLIDE): 1, int(mujoco.mjtJoint.mjJNT_HINGE): 1}
_JNT_QVEL_SIZE = {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 3,
                  int(mujoco.mjtJoint.mjJNT_SLIDE): 1, int(mujoco.mjtJoint.mjJNT_HINGE): 1}


class _Wrapper(object):
    '''Forwards unknown attribute reads/writes to the wrapped mujoco struct.'''
    _own_attrs = ()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_obj'), name)

    def __setattr__(self, name, value):
        if name.startswith('_') or name in type(self)._own_attrs or \
                isinstance(getattr(type(self), name, None), property):
            object.__setattr__(self, name, value)
        else:
            setattr(self._obj, name, value)

    def __dir__(self):
        return sorted(set(dir(type(self)) + list(self.__dict__) + dir(self._obj)))


class PyMjModel(_Wrapper):
    '''mujoco.MjModel with the mujoco_py 1.50 helper methods.'''

    def __init__(self, model, xml=None):
        object.__setattr__(self, '_obj', model)
        object.__setattr__(self, '_xml', xml)
        object.__setattr__(self, '_data', None)  # set by MjSim (needed for eq_active)
        object.__setattr__(self, '_names', {})

    @property
    def ptr(self):
        return self._obj

    # ---------- equality constraints (layout / location changed) ----------
    @property
    def eq_active(self):
        if self._data is None:
            # Without a sim there is no runtime state; expose the initial value.
            return self._obj.eq_active0
        return self._data.eq_active

    @eq_active.setter
    def eq_active(self, value):
        self.eq_active[:] = value

    @property
    def eq_data(self):
        # 1.50 weld layout: relpos[3], relquat[4]  ==  columns 3:10 in MuJoCo >= 3.
        if self._obj.neq == 0:
            return None
        return self._obj.eq_data[:, 3:10]

    # ---------------------------- naming ------------------------------
    def _name2id(self, objtype, name):
        idx = mujoco.mj_name2id(self._obj, objtype, name)
        if idx < 0:
            raise ValueError('No "{}" with name {} exists.'.format(
                mujoco.mju_type2Str(objtype), name))
        return idx

    def _id2name(self, objtype, idx):
        name = mujoco.mj_id2name(self._obj, objtype, idx)
        return name if name else None

    def _all_names(self, kind):
        if kind not in self._names:
            objtype, count = _NAMED_TYPES[kind]
            names = []
            for i in range(getattr(self._obj, count)):
                name = mujoco.mj_id2name(self._obj, objtype, i)
                names.append(name if name else None)
            self._names[kind] = tuple(names)
        return self._names[kind]

    def body_name2id(self, name): return self._name2id(mujoco.mjtObj.mjOBJ_BODY, name)
    def body_id2name(self, i): return self._id2name(mujoco.mjtObj.mjOBJ_BODY, i)
    def joint_name2id(self, name): return self._name2id(mujoco.mjtObj.mjOBJ_JOINT, name)
    def joint_id2name(self, i): return self._id2name(mujoco.mjtObj.mjOBJ_JOINT, i)
    def geom_name2id(self, name): return self._name2id(mujoco.mjtObj.mjOBJ_GEOM, name)
    def geom_id2name(self, i): return self._id2name(mujoco.mjtObj.mjOBJ_GEOM, i)
    def site_name2id(self, name): return self._name2id(mujoco.mjtObj.mjOBJ_SITE, name)
    def site_id2name(self, i): return self._id2name(mujoco.mjtObj.mjOBJ_SITE, i)
    def camera_name2id(self, name): return self._name2id(mujoco.mjtObj.mjOBJ_CAMERA, name)
    def camera_id2name(self, i): return self._id2name(mujoco.mjtObj.mjOBJ_CAMERA, i)
    def actuator_name2id(self, name): return self._name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    def actuator_id2name(self, i): return self._id2name(mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    def sensor_name2id(self, name): return self._name2id(mujoco.mjtObj.mjOBJ_SENSOR, name)
    def sensor_id2name(self, i): return self._id2name(mujoco.mjtObj.mjOBJ_SENSOR, i)
    def material_name2id(self, name): return self._name2id(mujoco.mjtObj.mjOBJ_MATERIAL, name)
    def material_id2name(self, i): return self._id2name(mujoco.mjtObj.mjOBJ_MATERIAL, i)

    @property
    def body_names(self): return self._all_names('body')
    @property
    def joint_names(self): return self._all_names('joint')
    @property
    def geom_names(self): return self._all_names('geom')
    @property
    def site_names(self): return self._all_names('site')
    @property
    def camera_names(self): return self._all_names('camera')
    @property
    def actuator_names(self): return self._all_names('actuator')
    @property
    def sensor_names(self): return self._all_names('sensor')
    @property
    def material_names(self): return self._all_names('material')

    # -------------------------- joint addresses ------------------------
    def _joint_addr(self, name, adr_field, sizes):
        jid = self.joint_name2id(name)
        adr = int(getattr(self._obj, adr_field)[jid])
        ndim = sizes[int(self._obj.jnt_type[jid])]
        return adr if ndim == 1 else (adr, adr + ndim)

    def get_joint_qpos_addr(self, name):
        '''int for 1-dof joints, (start, end) tuple for free/ball joints (as mujoco_py).'''
        return self._joint_addr(name, 'jnt_qposadr', _JNT_QPOS_SIZE)

    def get_joint_qvel_addr(self, name):
        return self._joint_addr(name, 'jnt_dofadr', _JNT_QVEL_SIZE)

    # -------------------------- serialization --------------------------
    def get_xml(self):
        if self._xml is not None:
            return self._xml
        raise NotImplementedError('Model was not created from XML; no XML available.')

    def get_mjb(self):
        buf = np.zeros(mujoco.mj_sizeModel(self._obj), dtype=np.uint8)
        mujoco.mj_saveModel(self._obj, None, buf)
        return buf.tobytes()


class PyMjData(_Wrapper):
    '''mujoco.MjData with the mujoco_py 1.50 named getters/setters.'''

    def __init__(self, data, model):
        object.__setattr__(self, '_obj', data)
        object.__setattr__(self, '_model', model)  # PyMjModel

    @property
    def ptr(self):
        return self._obj

    def _named(self, field, name2id, name):
        return getattr(self._obj, field)[name2id(name)].copy()

    def get_body_xpos(self, name): return self._named('xpos', self._model.body_name2id, name)
    def get_body_xquat(self, name): return self._named('xquat', self._model.body_name2id, name)
    def get_body_xmat(self, name): return self._named('xmat', self._model.body_name2id, name).reshape(3, 3)
    def get_geom_xpos(self, name): return self._named('geom_xpos', self._model.geom_name2id, name)
    def get_geom_xmat(self, name): return self._named('geom_xmat', self._model.geom_name2id, name).reshape(3, 3)
    def get_site_xpos(self, name): return self._named('site_xpos', self._model.site_name2id, name)
    def get_site_xmat(self, name): return self._named('site_xmat', self._model.site_name2id, name).reshape(3, 3)
    def get_camera_xpos(self, name): return self._named('cam_xpos', self._model.camera_name2id, name)
    def get_camera_xmat(self, name): return self._named('cam_xmat', self._model.camera_name2id, name).reshape(3, 3)

    # mujoco_py exposed xpos/xquat/xmat of bodies as body_xpos/body_xquat/body_xmat
    @property
    def body_xpos(self): return self._obj.xpos
    @property
    def body_xquat(self): return self._obj.xquat
    @property
    def body_xmat(self): return self._obj.xmat

    def _joint_slice(self, addr):
        return slice(addr[0], addr[1]) if isinstance(addr, tuple) else addr

    def get_joint_qpos(self, name):
        val = self._obj.qpos[self._joint_slice(self._model.get_joint_qpos_addr(name))]
        return val.copy() if isinstance(val, np.ndarray) else val

    def get_joint_qvel(self, name):
        val = self._obj.qvel[self._joint_slice(self._model.get_joint_qvel_addr(name))]
        return val.copy() if isinstance(val, np.ndarray) else val

    def set_joint_qpos(self, name, value):
        addr = self._model.get_joint_qpos_addr(name)
        if isinstance(addr, tuple):
            value = np.asarray(value)
            assert value.shape == (addr[1] - addr[0],), \
                'Value has incorrect shape %s: %s' % (name, value)
        self._obj.qpos[self._joint_slice(addr)] = value

    def set_joint_qvel(self, name, value):
        addr = self._model.get_joint_qvel_addr(name)
        if isinstance(addr, tuple):
            value = np.asarray(value)
            assert value.shape == (addr[1] - addr[0],), \
                'Value has incorrect shape %s: %s' % (name, value)
        self._obj.qvel[self._joint_slice(addr)] = value


class MjSimState(object):
    '''Same fields as mujoco_py.MjSimState.'''

    def __init__(self, time, qpos, qvel, act, udd_state):
        self.time = time
        self.qpos = qpos
        self.qvel = qvel
        self.act = act
        self.udd_state = udd_state

    def __eq__(self, other):
        if not isinstance(other, MjSimState):
            return NotImplemented
        return (self.time == other.time and np.array_equal(self.qpos, other.qpos) and
                np.array_equal(self.qvel, other.qvel) and
                ((self.act is None and other.act is None) or np.array_equal(self.act, other.act)) and
                self.udd_state == other.udd_state)

    def __repr__(self):
        return 'MjSimState(time=%r, qpos=%r, qvel=%r, act=%r, udd_state=%r)' % (
            self.time, self.qpos, self.qvel, self.act, self.udd_state)


def load_model_from_xml(xml_string):
    return PyMjModel(mujoco.MjModel.from_xml_string(xml_string), xml=xml_string)


def load_model_from_path(path):
    with open(path) as f:
        xml = f.read()
    return PyMjModel(mujoco.MjModel.from_xml_path(path), xml=xml)


def load_model_from_mjb(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.mjb') as f:
            f.write(path_or_bytes)
            f.flush()
            return PyMjModel(mujoco.MjModel.from_binary_path(f.name))
    return PyMjModel(mujoco.MjModel.from_binary_path(path_or_bytes))


class MjSim(object):
    '''
    Drop-in replacement for mujoco_py.MjSim (1.50 API subset).
    `model` may be a PyMjModel or a raw mujoco.MjModel.
    '''

    def __init__(self, model, data=None, nsubsteps=1, udd_callback=None):
        if isinstance(model, mujoco.MjModel):
            model = PyMjModel(model)
        if data is None:
            data = mujoco.MjData(model.ptr)
        elif isinstance(data, PyMjData):
            data = data.ptr
        self.model = model
        self.data = PyMjData(data, model)
        object.__setattr__(model, '_data', data)
        self.nsubsteps = nsubsteps
        self._udd_callback = None
        self.udd_state = {}
        self.udd_callback = udd_callback
        self._render_context = None

    # ------------------------------ udd ---------------------------------
    @property
    def udd_callback(self):
        return self._udd_callback

    @udd_callback.setter
    def udd_callback(self, value):
        self._udd_callback = value
        self.udd_state = {}
        self.step_udd()

    def step_udd(self):
        if self._udd_callback is None:
            self.udd_state = {}
            return
        schema = self.udd_state
        self.udd_state = self._udd_callback(self)
        assert isinstance(self.udd_state, dict), 'udd_callback must return a dict'
        if schema:
            assert set(schema.keys()) == set(self.udd_state.keys()), \
                'udd_state keys must not change between calls'

    # ---------------------------- stepping ------------------------------
    def _warning_counts(self):
        return [w.number for w in self.data.ptr.warning]

    def _check_warnings(self, before):
        if getattr(_ignore_warnings, 'value', False):
            return
        after = self._warning_counts()
        for i, (b, a) in enumerate(zip(before, after)):
            if a > b:
                raise MujocoException('Got MuJoCo Warning: {} (info {})'.format(
                    mujoco.mjtWarning(i).name, self.data.ptr.warning[i].lastinfo))

    def step(self, with_udd=True):
        if with_udd:
            self.step_udd()
        before = self._warning_counts()
        for _ in range(self.nsubsteps):
            mujoco.mj_step(self.model.ptr, self.data.ptr)
        self._check_warnings(before)

    def forward(self):
        before = self._warning_counts()
        mujoco.mj_forward(self.model.ptr, self.data.ptr)
        self._check_warnings(before)

    def reset(self):
        mujoco.mj_resetData(self.model.ptr, self.data.ptr)
        self.udd_state = {}
        self.step_udd()

    # ------------------------------ state -------------------------------
    def get_state(self):
        d = self.data.ptr
        act = d.act.copy() if self.model.ptr.na > 0 else None
        return MjSimState(d.time, d.qpos.copy(), d.qvel.copy(), act,
                          copy.deepcopy(self.udd_state))

    def set_state(self, value):
        d = self.data.ptr
        d.time = value.time
        d.qpos[:] = value.qpos
        d.qvel[:] = value.qvel
        if self.model.ptr.na > 0 and value.act is not None:
            d.act[:] = value.act
        self.udd_state = copy.deepcopy(value.udd_state)

    def set_state_from_flattened(self, value):
        nq, nv, na = self.model.ptr.nq, self.model.ptr.nv, self.model.ptr.na
        d = self.data.ptr
        d.time = value[0]
        d.qpos[:] = value[1:1 + nq]
        d.qvel[:] = value[1 + nq:1 + nq + nv]
        if na > 0:
            d.act[:] = value[1 + nq + nv:1 + nq + nv + na]

    # ----------------------------- render -------------------------------
    def render(self, width=None, height=None, *, camera_name=None, depth=False,
               mode='offscreen', device_id=-1):
        '''
        Offscreen render. NOTE: unlike mujoco_py (which returned images
        bottom-up), the image is returned top-down, i.e. ready to display.
        '''
        assert mode == 'offscreen', 'Only offscreen rendering is supported, use MjViewer for windows.'
        if self._render_context is None or self._render_context[0] != (width, height):
            if self._render_context is not None:
                self._render_context[1].close()
            self._render_context = ((width, height),
                                    mujoco.Renderer(self.model.ptr, height=height, width=width))
        renderer = self._render_context[1]
        if depth:
            renderer.enable_depth_rendering()
        else:
            renderer.disable_depth_rendering()
        renderer.update_scene(self.data.ptr, camera=camera_name if camera_name is not None else -1)
        return renderer.render()


def mj_ray(model, data, pnt, vec, geomgroup, flg_static, bodyexclude, geomid):
    '''Thin wrapper that accepts PyMjModel/PyMjData.'''
    if isinstance(model, PyMjModel):
        model = model.ptr
    if isinstance(data, PyMjData):
        data = data.ptr
    return mujoco.mj_ray(model, data, pnt, vec, geomgroup, flg_static, bodyexclude, geomid)


# --------------------------------------------------------------------------
# Viewer
# --------------------------------------------------------------------------
class glfw:
    '''
    GLFW key constants used by the viewers. mujoco.viewer reports GLFW key
    codes for key presses, so the original key handling code works unchanged.
    '''
    RELEASE = 0
    PRESS = 1
    KEY_ESCAPE = 256
    KEY_SPACE = 32
    KEY_RIGHT = 262
    KEY_LEFT = 263
    KEY_DOWN = 264
    KEY_UP = 265


for _c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
    setattr(glfw, 'KEY_' + _c, ord(_c))
for _c in '0123456789':
    setattr(glfw, 'KEY_' + _c, ord(_c))


class MjViewer(object):
    '''
    Minimal stand-in for mujoco_py.MjViewer built on mujoco.viewer.launch_passive.

    Subclasses keep the mujoco_py hooks:
      * key_callback(window, key, scancode, action, mods) is called on the main
        thread (inside render()) for each key press, with action == RELEASE so
        the original "trigger on key up" code paths fire.
      * add_overlay(gridpos, text1, text2) adds text drawn on the next render().
      * update_sim(sim) switches to another sim. A new model (every env reset
        builds a new world) is loaded into the same window, keeping the camera.
    The viewer paces rendering to real time (set `realtime = False` to run as fast
    as possible, like mujoco_py did).
    '''

    def __init__(self, sim, realtime=True):
        self.sim = sim
        self.realtime = realtime
        self._handle = None
        self._keys = deque()
        self._overlay = {}
        self._closed = False
        self._last_sync = None  # (wall time, sim time) of the last rendered frame
        self.vopt = mujoco.MjvOption()
        self._launch()

    def _launch(self):
        import mujoco.viewer
        if self._handle is not None:
            self._handle.close()
        self._handle = mujoco.viewer.launch_passive(
            self.sim.model.ptr, self.sim.data.ptr, key_callback=self._keys.append)
        # Same default as mujoco_py: track nothing, free camera.
        self._handle.opt.flags[:] = self.vopt.flags

    def update_sim(self, new_sim):
        old_model = self.sim.model.ptr
        self.sim = new_sim
        self._last_sync = None
        if new_sim.model.ptr is not old_model:
            self._load_model(new_sim)

    def _load_model(self, sim):
        '''Swap the model shown in the open window (instead of opening a new one).'''
        simulate = self._handle._get_sim() if self._handle is not None else None
        if simulate is None:
            self._launch()
            return
        cam = self._handle.cam
        saved = (cam.type, cam.lookat.copy(), cam.distance, cam.azimuth, cam.elevation)
        mujoco.mj_forward(sim.model.ptr, sim.data.ptr)
        # Same call the viewer uses for its initial load; blocks until the render
        # thread has switched to the new model.
        simulate.load(sim.model.ptr, sim.data.ptr, '')
        cam.type, cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = saved

    def add_overlay(self, gridpos, text1, text2):
        if gridpos not in self._overlay:
            self._overlay[gridpos] = ['', '']
        self._overlay[gridpos][0] += text1 + '\n'
        self._overlay[gridpos][1] += text2 + '\n'

    def key_callback(self, window, key, scancode, action, mods):
        if action != glfw.RELEASE:
            return
        if key == glfw.KEY_ESCAPE:
            self._closed = True

    def render(self):
        if self._closed or not self._handle.is_running():
            raise SystemExit(0)
        # Dispatch key presses queued by the viewer thread on this thread.
        while self._keys:
            key = self._keys.popleft()
            self.key_callback(None, key, 0, glfw.RELEASE, 0)
        if self._handle is None:
            return
        texts = [(int(mujoco.mjtFont.mjFONT_NORMAL), pos, t1.rstrip('\n'), t2.rstrip('\n'))
                 for pos, (t1, t2) in self._overlay.items()]
        self._overlay = {}
        self._handle.set_texts(texts)
        if self.realtime:
            self._wait_for_realtime()
        self._handle.sync()

    def _wait_for_realtime(self):
        now, sim_time = time.time(), self.sim.data.time
        if self._last_sync is not None:
            wall_elapsed = now - self._last_sync[0]
            sim_elapsed = sim_time - self._last_sync[1]
            if 0 < sim_elapsed < 1.0 and sim_elapsed > wall_elapsed:
                time.sleep(sim_elapsed - wall_elapsed)
        self._last_sync = (time.time(), sim_time)

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None
