"""Export the v3n8 reference (Wuji clip_002 retargeted) as flat per-frame tables and verify its conventions.

The v3n8 reference is NOT a lab recording: it is the Wuji official pen-spin dataset clip
02_continuous_single_axis/clip_002 retargeted to OrcaHand v1, refitted to the joint ranges measured
on the lab hand on 2026-11-30, retimed (V3 "v3n") and sliced at v3n frame 64 ("v3n8", 631 frames).

Reads ONLY the copies under ../reference/ (the files this release ships) and cross-checks them
against the running training environment of task OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR
(mjlab, play config, CPU):

  * the command term's per-frame reference (joint targets, wrist-local pen pose, wrist-local link
    positions, the 73-wide motion command) equals what this script computes from the clip npz;
  * the simulated palm (right_palm_link) sits at the clip's wrist_pose_w; after a reset the hand
    and pen sit exactly on reference frame 0;
  * policy observation layout, joint order, default joint positions, qpos0, control/physics rates,
    gravity in the palm frame;
  * timing: which reference frame the policy sees and acts on at each control tick of a play
    episode (frame 0 observed on ticks 0..49, ticks 0..48 with time_steps < 0, frame k at tick 49 + k);
  * the reference joint targets never lie outside the action clamp (profile command_range_rad,
    compared in float32 like the servo model does).

Writes ../demonstration_v3n8.csv, ../demonstration_v3n8.npz and ../verification.json. The NPZ is
written with fixed zip timestamps, so re-running on the same inputs reproduces SHA256SUMS exactly.

Run from the wuji-mjlab directory of the training workspace (paths contain spaces: quote them). If the
release folder sits next to the workspace (penspin_handoff_20261201/release/...), the relative path is:

  cd "<penspin_handoff_20261201>/orcahand_training_workspace/tasks/reorient/wuji-mjlab"
  MPLCONFIGDIR=/tmp/mpl WARP_CACHE_PATH=/tmp/warp \\
    python ../../../../release/policy_ftA10000_20261203/demonstration/tools/export_demonstration.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
REF = DEMO / 'reference'
WUJI_DATA = REF / 'tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/data'
V3 = REF / 'tasks/pen_spin/training/sim2real_20261130_v3'
PEN = REF / 'tasks/pen_spin/data'
TASK = 'OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR'
CLIP = WUJI_DATA / 'sim2real_20261130_v3n8/clips/orcahand_v1_lab20261130_v3n8/clip_002.npz'
PARENT = WUJI_DATA / 'sim2real_20261130_v3n/clips/orcahand_v1_lab20261130_v3n/clip_002.npz'
PREP = V3 / 'reports/v3n8_clip_002_preparation.npz'
PROFILE = WUJI_DATA / 'sim2real_20261130/profile.json'
ALIGNED = PEN / 'demo_repair/results/aligned/02_continuous_single_axis__clip_002/mapped.npz'
TRAJ = PEN / 'demo_repair/results/trajectory/02_continuous_single_axis__clip_002/reference.npz'
OFFICIAL = PEN / 'official/rawdata/clips/02_continuous_single_axis/clip_002.npz'

FRAME_DT = 0.02           # s, clip frame period == control period
SOURCE_FPS = 50.0         # the Wuji source clip and every derived clip are stored at 50 Hz
TRIM_START_FRAME = 92     # V3 removed source frames 0..91 (1.84 s) of clip2
LATE_START_V3N_FRAME = 64 # v3n8 frame 0 == v3n frame 64
AXIS_RADIUS_M = 0.10      # pen axis points at +-0.10 m along the pen +X (shaft) axis
TANH_SCALE_M = 0.15       # bounded = 0.15 * tanh(p / 0.15)
HOLD_S = 1.0              # play / deploy first-frame hold


# ---------------------------------------------------------------- quaternions, scalar first (w, x, y, z)

def qmul(a, b):
  aw, ax, ay, az = np.moveaxis(a, -1, 0)
  bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                   aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), -1)


def qconj(q):
  return np.concatenate((q[..., :1], -q[..., 1:]), -1)


def qapply(q, v):
  w, xyz = q[..., :1], q[..., 1:]
  t = 2.0 * np.cross(xyz, v)
  return v + w * t + np.cross(xyz, t)


def qnormalize(q):
  return q / np.linalg.norm(q, axis=-1, keepdims=True)


def slerp(q0, q1, s):
  q1 = np.where((np.sum(q0 * q1, -1) < 0)[..., None], -q1, q1)
  d = np.clip(np.sum(q0 * q1, -1), -1, 1)
  th = np.arccos(d)
  small = th < 1e-8
  so = np.where(small, 1.0, np.sin(th))
  w0 = np.where(small, 1 - s, np.sin((1 - s) * th) / so)
  w1 = np.where(small, s, np.sin(s * th) / so)
  return qnormalize(w0[..., None] * q0 + w1[..., None] * q1)


def sample_pose(pose, frames):
  """Pose sequence (N, 7, wxyz) at fractional frame indices: linear position, slerp rotation."""
  i0 = np.clip(np.floor(frames).astype(int), 0, len(pose) - 1)
  i1 = np.clip(i0 + 1, 0, len(pose) - 1)
  s = frames - i0
  pos = pose[i0, :3] * (1 - s)[:, None] + pose[i1, :3] * s[:, None]
  return np.concatenate((pos, slerp(pose[i0, 3:], pose[i1, 3:], s)), -1)


def sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def savez_deterministic(path, **arrays):
  """Like np.savez_compressed, but with fixed zip timestamps: identical inputs give identical bytes."""
  with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for key, value in arrays.items():
      buf = io.BytesIO()
      np.lib.format.write_array(buf, np.asanyarray(value), allow_pickle=False)
      info = zipfile.ZipInfo(key + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
      info.compress_type = zipfile.ZIP_DEFLATED
      info.external_attr = 0o644 << 16
      zf.writestr(info, buf.getvalue())


# ---------------------------------------------------------------- pure-numpy derivation from the shipped files

def derive():
  clip = {k: np.load(CLIP)[k] for k in np.load(CLIP).files}
  prep = np.load(PREP)
  parent = np.load(PARENT)
  profile = json.loads(PROFILE.read_text())
  n = len(clip['reference_qpos'])
  assert all(np.array_equal(clip[k], parent[k][LATE_START_V3N_FRAME:]) for k in clip), 'v3n8 != v3n[64:]'
  src = prep['source_frame_for_training'].astype(np.float64)
  assert src.shape == (n,) and int(prep['trim_start_frame']) == TRIM_START_FRAME

  # The reader (mdp/commands.py SingleHandTrackingReader) casts to float32, normalizes the
  # quaternions and expresses the pen and the links in the clip's wrist frame.
  q = clip['reference_qpos'].astype(np.float32)
  wrist = clip['wrist_pose_w'].astype(np.float32).astype(np.float64)
  wrist[:, 3:] = qnormalize(wrist[:, 3:])
  pen_w = clip['object_pose_w'].astype(np.float32).astype(np.float64)
  pen_w[:, 3:] = qnormalize(pen_w[:, 3:])
  inv = qconj(wrist[:, 3:])
  pen_palm = np.concatenate((qapply(inv, pen_w[:, :3] - wrist[:, :3]), qmul(inv, pen_w[:, 3:])), -1)
  link_w = clip['link_pos_w'].astype(np.float64)
  link_palm = qapply(inv[:, None, :].repeat(link_w.shape[1], 1), link_w - wrist[:, None, :3])
  template = np.array([[AXIS_RADIUS_M, 0, 0], [-AXIS_RADIUS_M, 0, 0]])
  pts = pen_palm[:, None, :3] + qapply(pen_palm[:, None, 3:].repeat(2, 1), template[None].repeat(n, 0))
  bounded = TANH_SCALE_M * np.tanh(pts / TANH_SCALE_M)
  shaft = qapply(pen_palm[:, 3:], np.array([[1.0, 0, 0]]).repeat(n, 0))
  qd = np.zeros_like(q, dtype=np.float64)
  qd[:-1] = np.diff(q.astype(np.float64), axis=0) / FRAME_DT
  qd[-1] = qd[-2]

  joints = profile['joints']
  slope = np.array([j['rad_per_tick'] for j in joints])
  offset = np.array([j['offset_rad'] for j in joints])
  ticks = (q.astype(np.float64) - offset) / slope

  # Upstream: the Wuji demonstration pen mapped into the OrcaHand palm frame by align.py (before
  # contact repair, V1/V2/V3 refits, smoothing and retiming), sampled at the same source instant.
  aligned = np.load(ALIGNED)
  orig_pen_palm = sample_pose(aligned['object_pose_palm'], src)
  traj = np.load(TRAJ)
  official = np.load(OFFICIAL)
  w_off = official['wrist_pose_w'].astype(np.float64)
  o_off = official['object_pose_w'].astype(np.float64)
  inv_off = qconj(qnormalize(w_off[:, 3:]))
  wuji_pen_wrist = np.concatenate((qapply(inv_off, o_off[:, :3] - w_off[:, :3]),
                                   qmul(inv_off, qnormalize(o_off[:, 3:]))), -1)

  return dict(clip=clip, n=n, src=src, q=q, qd=qd, ticks=ticks, profile=profile, wrist=wrist,
              pen_w=pen_w, pen_palm=pen_palm, link_w=link_w, link_palm=link_palm, pts=pts,
              bounded=bounded, shaft=shaft, orig_pen_palm=orig_pen_palm,
              motion_end_frame=int(traj['motion_end_frame']), wuji_pen_wrist=wuji_pen_wrist,
              official_frames=len(o_off))


# ---------------------------------------------------------------- the running training environment

def verify_in_env(d):
  sys.path.insert(0, 'src')
  import torch
  import wuji_mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from wuji_mjlab.tasks.pen_spin.mdp.observations import object_pose_wrist_local
  from wuji_mjlab.utils.task_cfg_utils import prepare_task_cfgs

  cfg, _ = prepare_task_cfgs(TASK, [], play=True)
  motion_cfg = cfg.commands['motion']
  # Load the clip this release ships, not the workspace copy (identical bytes; checked by sha).
  motion_cfg.recipe_path = str(WUJI_DATA / 'recipe/lab20261130_v3n8_clip2.json')
  motion_cfg.clips_root = str(WUJI_DATA / 'sim2real_20261130_v3n8/clips')
  motion_cfg.debug_vis = False
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=cfg, device='cpu')
  out = {'task': TASK, 'config': 'play (prepare_task_cfgs(play=True))'}
  motion = env.command_manager.get_term('motion')
  robot, pen = env.scene['robot'], env.scene['object']
  f = motion._frames
  n = d['n']

  def close(name, a, b, atol):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    err = float(np.max(np.abs(a - b)))
    out.setdefault('equalities', {})[name] = {'max_abs_diff': err, 'atol': atol, 'ok': err <= atol}
    assert err <= atol, (name, err)

  def quat_close(name, a, b, atol):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    b = np.where((np.sum(a * b, -1) < 0)[..., None], -b, b)  # q and -q are the same rotation
    close(name, a, b, atol)

  # 1. Command-owned reference == the per-frame tables written by this script.
  assert int(motion.trajectory_lengths[0]) == n
  out['frame_dt_s'] = float(motion.group.frame_dt)
  out['control_dt_s'] = float(env.step_dt)
  out['physics_dt_s'] = float(cfg.sim.mujoco.timestep)
  out['decimation'] = int(cfg.decimation)
  close('joint_pos_ref', f['joint_pos'].numpy(), d['q'], 0.0)
  close('joint_vel_ref', f['joint_vel'].numpy(), d['qd'], 1e-3)
  close('pen_pos_palm', f['object_pose'][:, :3].numpy(), d['pen_palm'][:, :3], 2e-6)
  quat_close('pen_quat_palm', f['object_pose'][:, 3:].numpy(), d['pen_palm'][:, 3:], 2e-6)
  close('link_pos_palm', f['link_pos'].numpy(), d['link_palm'], 2e-6)
  close('pen_axis_points_bounded', motion._bounded_object_axis_points.numpy().reshape(n, 2, 3), d['bounded'], 2e-6)
  close('pen_axis_points_raw', motion._object_axis_points.numpy().reshape(n, 2, 3), d['pts'], 2e-6)
  fixed = np.asarray(motion_cfg.fixed_wrist_pose_w, dtype=np.float64)
  close('clip_wrist_pose_w_vs_fixed_wrist_pose_w', d['wrist'], np.broadcast_to(fixed, d['wrist'].shape), 2e-7)
  command = torch.cat((f['joint_pos'], motion._bounded_object_axis_points, f['link_pos'].flatten(1)), -1).numpy()
  assert command.shape == (n, 73)
  out['fixed_wrist_pose_w'] = fixed.tolist()
  out['env_origin'] = env.scene.env_origins[0].tolist()

  # 2. Names, order, defaults of the controlled joints and observed links.
  joint_ids = robot.find_joints(motion.joint_names, preserve_order=True)[0]
  out['joint_names_command_order'] = list(motion.joint_names)
  out['link_names_command_order'] = list(motion_cfg.link_names)
  out['default_joint_pos'] = robot.data.default_joint_pos[0, joint_ids].tolist()
  m = env.sim.mj_model
  qpos0 = [float(m.qpos0[m.jnt_qposadr[m.joint(f'robot/{j}').id]]) for j in motion.joint_names]
  jrange = [m.jnt_range[m.joint(f'robot/{j}').id].tolist() for j in motion.joint_names]
  out['mjcf_qpos0_rad'] = qpos0
  out['joint_range_rad_measured_hand_spec'] = jrange
  by = {j['training_joint']: j for j in d['profile']['joints']}
  out['profile_joint_for_command_joint'] = {j: by[j]['joint'] for j in motion.joint_names}
  assert [by[j]['joint'] for j in motion.joint_names] == [j['joint'] for j in d['profile']['joints']]
  out['robot_joint_names_all'] = list(robot.joint_names)

  # 3. Observation layout (policy group).
  om = env.observation_manager
  names = list(om.active_terms['policy'])
  dims = [list(x) for x in om.group_obs_term_dim['policy']]
  out['policy_obs_terms'] = [[nm, dm] for nm, dm in zip(names, dims)]
  pterms = cfg.observations['policy'].terms
  out['policy_obs_camera_params_play'] = {k: (list(v) if isinstance(v, tuple) else v)
                                          for k, v in pterms['object_pose'].params.items()
                                          if k not in ('robot_cfg', 'object_cfg')}
  out['policy_obs_camera_func'] = pterms['object_pose'].func.__name__
  out['policy_obs_joint_vel_scale'] = pterms['joint_vel'].scale

  # 4. Reset (play: hold frame 0 for 1 s) -> hand and pen exactly on reference frame 0.
  obs, _ = env.reset(seed=0)
  palm_id = robot.find_bodies(('right_palm_link',), preserve_order=True)[0][0]
  palm_pos = robot.data.body_link_pos_w[0, palm_id].numpy().astype(np.float64)
  palm_quat = robot.data.body_link_quat_w[0, palm_id].numpy().astype(np.float64)
  close('sim_palm_pos_w_vs_clip_wrist', palm_pos, d['wrist'][0, :3], 1e-5)
  quat_close('sim_palm_quat_w_vs_clip_wrist', palm_quat, d['wrist'][0, 3:], 1e-5)
  gravity_palm = qapply(qconj(palm_quat), np.array([0.0, 0.0, -1.0]))
  out['gravity_unit_vector_in_palm_frame'] = gravity_palm.tolist()
  up_palm = -gravity_palm  # world up expressed in the palm frame
  # Canonical tilt numbers: angles of the palm-frame AXES themselves (not anatomical directions).
  out['gravity_palm_frame_angles_deg'] = {
    'palm_plus_y_vs_world_up': float(np.degrees(np.arccos(np.clip(up_palm[1], -1, 1)))),
    'palm_plus_z_elevation_above_horizontal': float(np.degrees(np.arcsin(np.clip(up_palm[2], -1, 1)))),
    'note': 'palm +Y (palm-side normal axis) is this many degrees from vertical-up; palm +Z (toward the '
            'fingertips) has this elevation (negative = below horizontal). These are the canonical numbers.',
  }
  axes_w = {f'palm_{a}_axis_in_world': qapply(palm_quat, e).tolist()
            for a, e in zip('xyz', np.eye(3))}
  out['palm_axes_in_world'] = {
    'description': 'Unit palm (right_palm_link) +X, +Y, +Z axes expressed in world coordinates, i.e. the '
                   'COLUMNS of the rotation matrix R_world_palm (which maps palm-frame vectors to world: '
                   'v_world = R_world_palm @ v_palm). World +Z is up.',
    **axes_w,
  }
  # Palm-side normal in the palm frame, from forward kinematics of the training model: the
  # direction a middle fingertip moves when its MCP flexes, orthogonal to the finger direction.
  import mujoco
  mk = mujoco.MjData(m)
  def tip_in_palm(mcp):
    mk.qpos[:] = m.qpos0
    for j in motion.joint_names:
      mk.qpos[m.jnt_qposadr[m.joint(f'robot/{j}').id]] = 0.0
    mk.qpos[m.jnt_qposadr[m.joint('robot/right_finger3_joint1').id]] = mcp
    mujoco.mj_kinematics(m, mk)
    pb = m.body('robot/right_palm_link').id
    rot = mk.xmat[pb].reshape(3, 3)
    at = lambda name: rot.T @ (mk.xpos[m.body(f'robot/{name}').id] - mk.xpos[pb])
    return at('right_finger3_link3'), at('right_finger3_link1')
  tip0, base0 = tip_in_palm(0.0)
  tip1, _ = tip_in_palm(1.0)
  finger_dir = (tip0 - base0) / np.linalg.norm(tip0 - base0)
  move = tip1 - tip0
  normal = move - finger_dir * (move @ finger_dir)
  normal /= np.linalg.norm(normal)
  out['palm_frame_axes_from_fk'] = {
    'note': 'ANATOMICAL directions from forward kinematics (middle finger MCP->distal at q = 0, and the '
            'direction its tip moves when the MCP flexes). They are about 0.6 deg off the palm +Z / +Y axes, '
            'so their angles (13.4 / 13.3 deg) are a different measure from the canonical palm-axis numbers '
            'in gravity_palm_frame_angles_deg (12.8 / 12.6 deg).',
    'finger_direction_middle_mcp_to_distal_at_q0': finger_dir.round(4).tolist(),
    'palm_side_normal': normal.round(4).tolist(),
    'angle_palm_side_normal_vs_world_up_deg': float(np.degrees(np.arccos(np.clip(normal @ -gravity_palm, -1, 1)))),
    'angle_finger_direction_vs_horizontal_deg': float(np.degrees(np.arcsin(np.clip(finger_dir @ -gravity_palm, -1, 1)))),
  }
  out['time_steps_after_reset'] = int(motion.time_steps[0])
  close('sim_joint_pos_after_reset_vs_frame0', robot.data.joint_pos[0, joint_ids].numpy(), d['q'][0], 1e-5)
  from mjlab.managers import SceneEntityCfg
  pcfg = SceneEntityCfg('robot', body_names=('right_palm_link',))
  pcfg.resolve(env.scene)
  pen_local = object_pose_wrist_local(env, pcfg, SceneEntityCfg('object')).numpy()[0]
  close('sim_pen_pos_palm_after_reset_vs_frame0', pen_local[:3], d['pen_palm'][0, :3], 1e-5)
  quat_close('sim_pen_quat_palm_after_reset_vs_frame0', pen_local[3:], d['pen_palm'][0, 3:], 1e-5)
  link_ids = robot.find_bodies(motion_cfg.link_names, preserve_order=True)[0]
  lw = robot.data.body_link_pos_w[0, link_ids].numpy().astype(np.float64)
  lp = qapply(np.broadcast_to(qconj(palm_quat), (len(link_ids), 4)), lw - palm_pos)
  err = np.linalg.norm(lp - d['link_palm'][0], axis=-1)
  out['fk_link_pos_vs_clip_link_pos_frame0_mm'] = {'max': float(1000 * err.max()), 'per_link': (1000 * err).round(4).tolist()}

  # 5. Timing in a play episode: record, per control step, the frame in the observation and the
  #    frame the residual is added to (action processing happens before the command advances).
  action = env.action_manager.get_term('joint_pos')
  acted = []
  original = action.process_actions

  def spy(a):
    acted.append(int(motion.frame_ids[0]))
    return original(a)
  action.process_actions = spy
  pol = obs['policy']
  steps = []
  hold = -int(motion.time_steps[0])
  total = hold + n + 2
  zero = torch.zeros(1, action.action_dim)
  for i in range(total):
    t_obs = int(motion.time_steps[0])
    frame_obs = int(motion.frame_ids[0])
    cmd_obs = pol[0, :73].numpy().astype(np.float64)
    cmd_err = float(np.max(np.abs(cmd_obs - command[frame_obs])))
    result = env.step(zero)
    obs = result[0]
    terminated = bool(result[2][0]) if len(result) > 2 else False
    truncated = bool(result[3][0]) if len(result) > 3 else False
    steps.append(dict(step=i, time_steps=t_obs, frame_in_obs=frame_obs, frame_acted_on=acted[-1],
                      obs_command_max_abs_err=cmd_err, terminated=terminated, truncated=truncated))
    pol = obs['policy']
    if terminated or truncated:
      break
  action.process_actions = original
  assert all((s['time_steps'] < 0) == (s['step'] < hold) for s in steps)
  assert steps[hold]['time_steps'] == 0 and steps[hold]['frame_in_obs'] == 0
  out['play_timing'] = {
    'rule': f'frame 0 is observed on ticks 0..{hold}; ticks 0..{hold - 1} have time_steps < 0 (HOLD); tick {hold} '
            f'is frame 0 with time_steps 0 (= the deploy\'s first POLICY tick); frame k is observed and acted on '
            f'at tick {hold} + k; {hold + n} ticks in total (0.02 s each)',
    'hold_steps': hold,
    'first_steps': steps[:3],
    'around_release': steps[hold - 1:hold + 3],
    'last_steps': steps[-3:],
    'rule_verified': all(s['frame_in_obs'] == max(0, s['step'] - hold) == s['frame_acted_on'] for s in steps),
    'obs_command_equals_table_row': max(s['obs_command_max_abs_err'] for s in steps),
    'episode_steps_until_reference_end': len(steps),
  }
  out['policy_obs_dim'] = int(pol.shape[-1])
  env.close()
  return out, command


# ---------------------------------------------------------------- outputs

def write(d, env_out, command):
  n, src, prof = d['n'], d['src'], d['profile']
  joints = prof['joints']
  short = [j['joint'].removeprefix('right_') for j in joints]
  frame = np.arange(n)
  src_t = src / SOURCE_FPS
  in_motion = src <= d['motion_end_frame'] + 1e-9
  # Measured, not round(HOLD_S / FRAME_DT) = 50: the reset path advances the command once, so a
  # 1.0 s hold leaves time_steps = -49 after reset. Frame k (k >= 0) is observed and acted on at
  # control step hold_steps + k; frame 0 is also shown (held) at steps 0 .. hold_steps - 1.
  hold_steps = int(env_out['play_timing']['hold_steps'])
  assert hold_steps == -int(env_out['time_steps_after_reset'])
  o = d['orig_pen_palm']
  dpos = np.linalg.norm(d['pen_palm'][:, :3] - o[:, :3], axis=1)
  oshaft = qapply(o[:, 3:], np.array([[1.0, 0, 0]]).repeat(n, 0))
  dshaft = np.degrees(np.arccos(np.clip(np.sum(oshaft * d['shaft'], 1), -1, 1)))
  after_trim = src_t - TRIM_START_FRAME / SOURCE_FPS
  shaft_rate = np.degrees(np.arccos(np.clip(np.sum(d['shaft'][1:] * d['shaft'][:-1], 1), -1, 1))) / FRAME_DT

  # Action clamp: the servo model clamps target = q_ref + residual to profile command_range_rad in
  # float32 (mdp/lab20261130.py MeasuredServo: self.lo / self.hi). Compare in float32 too; comparing the
  # float32 reference with the float64 bounds wrongly suggests frames "below the clamp".
  cr = np.array([j['command_range_rad'] for j in joints], dtype=np.float64)
  lo32, hi32 = cr[:, 0].astype(np.float32), cr[:, 1].astype(np.float32)
  q32 = d['q'].astype(np.float32)
  assert np.array_equal(np.clip(q32, lo32, hi32), q32), 'reference outside command_range_rad'
  q64, lo, hi = q32.astype(np.float64), lo32.astype(np.float64), hi32.astype(np.float64)
  boundary = {}
  for i, s in enumerate(short):
    row = {
      'lower_exact_float32': float(np.mean(q32[:, i] == lo32[i])),
      'upper_exact_float32': float(np.mean(q32[:, i] == hi32[i])),
      'lower_within_1e-6_rad': float(np.mean(q64[:, i] <= lo[i] + 1e-6)),
      'upper_within_1e-6_rad': float(np.mean(q64[:, i] >= hi[i] - 1e-6)),
      'lower_within_1_deg': float(np.mean(q64[:, i] <= lo[i] + np.radians(1.0))),
      'upper_within_1_deg': float(np.mean(q64[:, i] >= hi[i] - np.radians(1.0))),
    }
    if any(row.values()):
      boundary[s] = row

  # Anchor rows printed in the README: frame 0, the first frame at or after each nominal "source time
  # after trim" quoted in the project, the last moving frame, the first static-tail frame, the last frame.
  last_moving = int(np.nonzero(in_motion)[0][-1])
  anchors = [(0, 'start grasp')]
  for nominal in (1.0, 1.6, 2.4, 5.75, 7.0):
    anchors.append((int(np.argmax(after_trim >= nominal - 1e-12)), f'first frame at or after {nominal} s after trim'))
  anchors += [(last_moving, 'last moving frame'), (last_moving + 1, 'static tail begins'), (n - 1, 'last frame')]
  anchor_rows = [dict(note=note, v3n8_frame=k, reference_time_s=float(k * FRAME_DT),
                      play_control_step=int(k + hold_steps), source_frame=float(src[k]),
                      source_time_s=float(src_t[k]), source_time_after_trim_s=float(after_trim[k]))
                 for k, note in anchors]
  k16, k24 = anchors[2][0], anchors[3][0]
  k575, k70 = anchors[4][0], anchors[5][0]
  window = shaft_rate[k575:k70 - 1]  # rates between consecutive frames inside [5.75, 7.0) s after trim

  cols = {
    'v3n8_frame': frame,
    'v3n_frame': frame + LATE_START_V3N_FRAME,
    'reference_time_s': frame * FRAME_DT,
    'play_control_step': frame + hold_steps,
    'source_frame': src,
    'source_time_s': src_t,
    'source_time_after_trim_s': src_t - TRIM_START_FRAME / SOURCE_FPS,
    'source_in_motion': in_motion.astype(int),
  }
  for i, s in enumerate(short):
    cols[f'q_{s}_rad'] = d['q'][:, i].astype(np.float64)
  for i, s in enumerate(short):
    cols[f'ticks_{s}'] = d['ticks'][:, i]
  for name, arr in (('palm_w', d['wrist']), ('pen_w', d['pen_w']), ('pen_palm', d['pen_palm'])):
    for k, c in enumerate(('x_m', 'y_m', 'z_m', 'qw', 'qx', 'qy', 'qz')):
      cols[f'{name}_{c}'] = arr[:, k]
  for k, c in enumerate('xyz'):
    cols[f'pen_palm_shaft_{c}'] = d['shaft'][:, k]
  for p, label in ((0, 'atop'), (1, 'abot')):
    for k, c in enumerate('xyz'):
      cols[f'pen_palm_{label}_pt_{c}_m'] = d['pts'][:, p, k]
  for p, label in ((0, 'atop'), (1, 'abot')):
    for k, c in enumerate('xyz'):
      cols[f'obs_pen_{label}_pt_{c}'] = d['bounded'][:, p, k]
  for k, c in enumerate(('x_m', 'y_m', 'z_m', 'qw', 'qx', 'qy', 'qz')):
    cols[f'orig_pen_palm_{c}'] = o[:, k]
  cols['ref_minus_orig_pen_pos_mm'] = 1000 * dpos
  cols['ref_minus_orig_pen_shaft_deg'] = dshaft

  csv_path = DEMO / 'demonstration_v3n8.csv'
  keys = list(cols)
  ints = {'v3n8_frame', 'v3n_frame', 'play_control_step', 'source_in_motion'}
  with csv_path.open('w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(keys)
    for r in range(n):
      w.writerow([str(int(cols[k][r])) if k in ints else f'{float(cols[k][r]):.9g}' for k in keys])

  g = env_out['gravity_unit_vector_in_palm_frame']
  ga = env_out['gravity_palm_frame_angles_deg']
  meta = dict(
    task=TASK, clip='orcahand_v1_lab20261130_v3n8/clip_002', clip_sha256=sha256(CLIP),
    reference='the v3n8 reference (Wuji clip_002 retargeted): Wuji official pen-spin dataset clip '
              '02_continuous_single_axis/clip_002 (MediaPipe hand landmarks + pen pose, 658 frames at 50 Hz) '
              'retargeted to OrcaHand v1, refitted to the joint ranges measured on the lab hand on 2026-11-30, '
              'V3 variant v3n (trimmed at source frame 92 = 1.84 s, retimed x1.228 to the measured servo budget, '
              '695 frames), sliced at v3n frame 64 (0.818 s after the trim) = v3n8 (631 frames). '
              'Not a lab recording; "20261130" is the date of the lab hardware measurements.',
    quaternion_order='wxyz (scalar first, Hamilton, active rotation body->frame; MuJoCo/mjlab convention)',
    quaternion_sign='not canonical: this file keeps the raw sign (no w >= 0 normalization; '
                    f'{int(np.sum(d["pen_palm"][:, 3] < 0))} of {n} pen_pose_palm rows have w < 0), while the rollout '
                    'traces store w >= 0. Compare rotations or shaft axes, never quaternion components.',
    gravity_in_palm_frame=f'({g[0]:.4f}, {g[1]:.4f}, {g[2]:.4f}): palm +Y is {ga["palm_plus_y_vs_world_up"]:.1f} deg '
                          f'from vertical-up, palm +Z (fingers) points {-ga["palm_plus_z_elevation_above_horizontal"]:.1f} '
                          'deg below horizontal',
    units='metres, radians, seconds; ticks = Feetech STS3215 encoder ticks (2026-11-30 linear map)',
    world_frame='training scene world: +Z up, gravity -Z (9.81 m/s^2), env origin (0,0,0)',
    palm_frame="robot body 'right_palm_link' of the OrcaHand v1 training model (== clip wrist_pose_w)",
    pen_frame="pen body 'cube' of aruco_pen250 pen_tracking.xml: origin at the shaft midpoint, +X toward A_top",
    frame_dt=FRAME_DT, source_fps=SOURCE_FPS, trim_start_frame=TRIM_START_FRAME,
    late_start_v3n_frame=LATE_START_V3N_FRAME, axis_point_radius_m=AXIS_RADIUS_M,
    object_position_tanh_scale_m=TANH_SCALE_M, play_first_frame_hold_s=HOLD_S,
    play_control_step=f'control tick (0 = first policy call after reset) at which the play config observes and acts on '
                      f'this frame. Frame 0 is observed on ticks 0..{hold_steps}: ticks 0..{hold_steps - 1} have '
                      f'time_steps < 0 (HOLD), tick {hold_steps} is frame 0 with time_steps 0 (= the deploy\'s first '
                      f'POLICY tick); frame k at tick {hold_steps} + k; {hold_steps + n} ticks in total (measured, see '
                      'verification.json)',
    clip_length=f'{n} frames at 50 fps, one frame per 0.02 s control tick: {n * FRAME_DT:.2f} s of frames, '
                f'{(n - 1) * FRAME_DT:.2f} s span from the first to the last frame',
    source_motion_end_frame=d['motion_end_frame'],
    orig_pen_palm='Wuji official clip_002 pen pose mapped into the OrcaHand palm frame by demo_repair/scripts/align.py '
                  '(results/aligned/.../mapped.npz object_pose_palm), linear/slerp-sampled at source_frame; '
                  'before contact repair, V1/V2/V3 refits, pen smoothing and retiming',
  )
  savez_deterministic(
    DEMO / 'demonstration_v3n8.npz',
    v3n8_frame=frame, v3n_frame=frame + LATE_START_V3N_FRAME, reference_time_s=frame * FRAME_DT,
    play_control_step=frame + hold_steps, source_frame=src, source_time_s=src_t,
    source_time_after_trim_s=src_t - TRIM_START_FRAME / SOURCE_FPS, source_in_motion=in_motion,
    joint_names=np.array(short), training_joint_names=np.array([j['training_joint'] for j in joints]),
    servo_ids=np.array([j['servo_id'] for j in joints]),
    rad_per_tick=np.array([j['rad_per_tick'] for j in joints]),
    offset_rad=np.array([j['offset_rad'] for j in joints]),
    command_range_rad=np.array([j['command_range_rad'] for j in joints]),
    hard_range_rad=np.array([j['hard_range_rad'] for j in joints]),
    q_ref_rad=d['q'].astype(np.float64), qd_ref_rad_s=d['qd'], ticks_ref=d['ticks'],
    palm_pose_w=d['wrist'], pen_pose_w=d['pen_w'], pen_pose_palm=d['pen_palm'],
    pen_shaft_palm=d['shaft'], pen_axis_points_palm=d['pts'], obs_pen_axis_points_bounded=d['bounded'],
    link_names=np.array(env_out['link_names_command_order']), link_pos_w=d['link_w'], link_pos_palm=d['link_palm'],
    motion_command_73=command.astype(np.float32),
    orig_pen_pose_palm=d['orig_pen_palm'], ref_minus_orig_pen_pos_mm=1000 * dpos,
    ref_minus_orig_pen_shaft_deg=dshaft,
    metadata=json.dumps(meta),
  )
  env_out['outputs'] = {
    'csv_columns': keys,
    'rows': int(n),
    'ref_minus_orig_pen_pos_mm': {'median': float(np.median(1000 * dpos)), 'p95': float(np.percentile(1000 * dpos, 95)),
                                  'max': float(np.max(1000 * dpos))},
    'ref_minus_orig_pen_shaft_deg': {'median': float(np.median(dshaft)), 'p95': float(np.percentile(dshaft, 95)),
                                     'max': float(np.max(dshaft))},
    'source_frame_range': [float(src[0]), float(src[-1])],
    'source_time_after_trim_range_s': [float(after_trim[0]), float(after_trim[-1])],
    'source_frames_per_tick': {'min': float(np.diff(src).min()), 'max': float(np.diff(src).max())},
    'clip_length': {'frames': int(n), 'frames_times_dt_s': float(n * FRAME_DT),
                    'span_first_to_last_s': float((n - 1) * FRAME_DT)},
    'anchor_rows': anchor_rows,
    'shaft_turn_deg_between_anchor_1.6_and_2.4': float(np.degrees(np.arccos(np.clip(d['shaft'][k16] @ d['shaft'][k24], -1, 1)))),
    'shaft_rate_deg_s_5.75_to_7.0_after_trim': {'median': float(np.median(window)), 'max': float(window.max()),
                                                'frame_of_max': int(k575 + np.argmax(window))},
    'shaft_rate_peak': {'deg_s': float(shaft_rate.max()), 'between_frames': [int(shaft_rate.argmax()), int(shaft_rate.argmax()) + 1],
                        'source_time_after_trim_s': float(after_trim[int(shaft_rate.argmax())])},
    'static_tail_max_step': {'joint_mrad': float(1000 * np.abs(np.diff(q64[last_moving + 1:], axis=0)).max()),
                             'pen_mm': float(1000 * np.linalg.norm(np.diff(d['pen_palm'][last_moving + 1:, :3], axis=0), axis=1).max())},
    'quaternion_sign': {
      'note': 'raw sign kept (no w >= 0 normalization); q and -q are the same rotation. Rollout traces store '
              'w >= 0. Compare rotations or shaft axes, never quaternion components.',
      'rows_with_w_negative': {'pen_pose_palm': int(np.sum(d['pen_palm'][:, 3] < 0)),
                               'pen_pose_w': int(np.sum(d['pen_w'][:, 3] < 0)),
                               'orig_pen_pose_palm': int(np.sum(o[:, 3] < 0)),
                               'palm_pose_w': int(np.sum(d['wrist'][:, 3] < 0))},
      'rows': int(n),
    },
    'reference_vs_action_clamp': {
      'note': 'share of frames on or near the profile command_range_rad bound (the action clamp; NOT the MJCF '
              'ctrlrange). Clipping the float32 reference to the float32 bounds changes no value: the reference '
              'never lies outside the clamp.',
      'reference_outside_clamp_frames': 0,
      'per_joint': boundary,
    },
    'frames_in_source_motion': int(in_motion.sum()),
    'first_static_tail_v3n8_frame': int(np.argmax(~in_motion)) if (~in_motion).any() else None,
    'pen_palm_frame0': d['pen_palm'][0].tolist(),
    'q_ref_frame0': d['q'][0].astype(float).tolist(),
    'ticks_ref_frame0': d['ticks'][0].tolist(),
    'pen_palm_ranges_m': {'min': d['pen_palm'][:, :3].min(0).tolist(), 'max': d['pen_palm'][:, :3].max(0).tolist()},
    'pen_palm_speed_m_s': {'median': float(np.median(np.linalg.norm(np.diff(d['pen_palm'][:, :3], axis=0), axis=1) / FRAME_DT)),
                           'max': float(np.max(np.linalg.norm(np.diff(d['pen_palm'][:, :3], axis=0), axis=1) / FRAME_DT))},
    'pen_shaft_rate_deg_s': {'median': float(np.median(np.degrees(np.arccos(np.clip(np.sum(d['shaft'][1:] * d['shaft'][:-1], 1), -1, 1))) / FRAME_DT)),
                             'max': float(np.max(np.degrees(np.arccos(np.clip(np.sum(d['shaft'][1:] * d['shaft'][:-1], 1), -1, 1))) / FRAME_DT))},
    'wuji_wrist_frame_pen_pos_range_m': {'min': d['wuji_pen_wrist'][:, :3].min(0).tolist(),
                                         'max': d['wuji_pen_wrist'][:, :3].max(0).tolist()},
  }
  (DEMO / 'verification.json').write_text(json.dumps(env_out, indent=2) + '\n')


def main():
  d = derive()
  env_out, command = verify_in_env(d)
  write(d, env_out, command)
  print(json.dumps({k: env_out[k] for k in ('play_timing', 'gravity_unit_vector_in_palm_frame',
                                            'gravity_palm_frame_angles_deg', 'policy_obs_terms')}, indent=2))
  print('ok')


if __name__ == '__main__':
  main()
