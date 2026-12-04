#!/usr/bin/env python3
"""Build docs/policy_io.json from tools/dump_io_runtime.json (measured by dump_io.py) plus the semantic
annotations below (source on hardware, frame, units, representation). Numbers come from the runtime dump;
only descriptions, file:line citations and the checkpoint-selection figures quoted from the release's GPU
evaluation are written here by hand.

  python3 -B tools/build_policy_io.py       # from the docs/ directory (plain python3, no dependencies)
"""
from __future__ import annotations

import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
rt = json.loads((DOCS / 'tools' / 'dump_io_runtime.json').read_text())

SRC = 'orcahand_training_workspace/tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin'
MJLAB = 'site-packages/mjlab'
JOINTS = [j['training_joint'] for j in rt['joint_table']]
LAB = {j['training_joint']: j['lab_joint'] for j in rt['joint_table']}
LINKS = rt['link_names_in_motion_command']
pol_train = {t['name']: t for t in rt['observation_manager_train']['policy']['terms']}
pol_play = {t['name']: t for t in rt['observation_manager_play']['policy']['terms']}
geo = rt['geometry']
ck = rt['checkpoint']
xyz = ('x', 'y', 'z')
PTS = [f'{p}.{c}' for p in ('p_plus(A_top side)', 'p_minus(A_bottom side)') for c in xyz]
REFERENCE_NAME = 'the v3n8 reference (Wuji clip_002 retargeted)'
assert ck['iteration'] == 10000 and ck['file'] == 'model_10000.pt', ck


def term(name, **ann):
  t, p = pol_train[name], pol_play[name]
  assert t['slice'] == p['slice'] and t['dim'] == p['dim'] and t['function'] == p['function']
  out = {'index': t['index'], 'name': name, 'slice': t['slice'], 'dim': t['dim'], 'function': t['function'],
         'defined_at': t['defined_at'], 'params_train': t['params'], 'params_play': p['params'],
         'scale': t['scale'], 'clip': t['clip'], 'noise_train': t['noise'], 'noise_play': p['noise'],
         'delay_lag_ticks': [t['delay_min_lag'], t['delay_max_lag']], 'history_length': t['history_length']}
  if 'instance_state' in t:
    out['camera_model_train'] = t['instance_state']
    out['camera_model_play'] = p['instance_state']
  out.update(ann)
  return out


motion = term(
  'motion',
  source_on_hardware=f'reference table ({REFERENCE_NAME}), indexed by the reference frame; no measurement. '
                     'reference_command_v3n8_clip_002.npz["command"][frame] holds exactly these 73 values per frame.',
  rate='50 Hz; advances one reference frame per control tick (see timing)',
  noise_note='no noise, no delay, train and play',
  computation=f'SingleHandTrackingCommand.command ({SRC}/mdp/commands.py:457-463) = concat(joint_pos, '
              f'bounded_object_axis_points, link_pos.flatten) of the current frame (frame_ids, commands.py:400-403)',
  layout=[
    {'slice': [0, 16], 'name': 'ref_joint_pos', 'units': 'rad', 'frame': 'joint space (MuJoCo qpos)',
     'elements': JOINTS, 'representation': 'reference joint angles of the v3n8 reference, policy joint order',
     'computation': f'clip reference_qpos ({SRC}/mdp/commands.py:727)'},
    {'slice': [16, 22], 'name': 'ref_pen_axis_points_bounded', 'units': 'm (tanh-bounded)', 'frame': 'palm (right_palm_link)',
     'elements': PTS,
     'representation': 'two points on the reference pen shaft at +/-0.10 m along pen +X (+X point first), each '
                       'coordinate mapped by 0.15*tanh(c/0.15); same transform as object_pose',
     'computation': f'reference pen pose in the reference palm frame: subtract_frame_transforms(wrist_pose_w, '
                    f'object_pose_w) ({SRC}/mdp/commands.py:751-757); points/bound ({SRC}/mdp/observations.py:144-183, '
                    f'commands.py:240-244)'},
    {'slice': [22, 73], 'name': 'ref_link_pos', 'units': 'm', 'frame': 'palm (right_palm_link)',
     'elements': [f'{l}.{c}' for l in LINKS for c in xyz],
     'representation': 'reference body-origin positions of 17 hand bodies (not bounded); right_palm_link is always 0 '
                       'and the link1 knuckle bodies are constant',
     'computation': f'world_points_to_wrist_local(link_pos_w) ({SRC}/mdp/commands.py:758-762, observations.py:86-89)'},
  ])

joint_pos = term(
  'joint_pos',
  source_on_hardware='servo encoders (STS3215 present position, ticks), converted with the lab mapping '
                     'qpos_rad = rad_per_tick * ticks + offset_rad (orcahand_sim2real_info_20261130/joint_mapping/'
                     'joint_mapping.json, 2026-11-30 map; identical slopes/offsets to the training profile.json, '
                     'sha256 cec38f52...). Do not clamp.',
  frame='joint space: MuJoCo qpos of the official OrcaHand v1 MJCF (includes each joint\'s ref); policy joint order',
  units='rad', representation='absolute joint angle minus default_joint_pos; default_joint_pos is 0 for all 16 joints '
                              '(verified), so this is the absolute qpos',
  elements=JOINTS, rate='50 Hz, sampled at the control tick (sim latency 0)',
  computation=f'measured_joint_pos ({SRC}/mdp/lab20261130.py:192-197): servo.nominal_position(true qpos) - default '
              f'(nominal_position: lab20261130.py:92-93)',
  noise_note='train: + U(-0.015, 0.015) rad per joint per tick (verified: min/max/std '
             f"{rt['joint_obs_noise_train']['joint_pos_obs_minus_nominal_calibrated_rad']}); per-world calibration "
             'error true = anchor + scale*(nominal - anchor) + offset (scale +/-2..3.3 %, offset +/-1.5..5.5 deg, fixed '
             'per simulated world for the whole run) shared by commands and readings; not quantized. play: none.')

joint_vel = term(
  'joint_vel',
  source_on_hardware='no velocity sensor is modelled: the sim uses the exact MuJoCo joint velocity at the tick. On '
                     'hardware estimate it (finite difference of encoder angles, or the servo present-speed register) '
                     'and convert to rad/s in the same qpos convention, then multiply by 0.25.',
  frame='joint space, policy joint order', units='0.25 * rad/s',
  representation='joint velocity / calibration_scale, minus default_joint_vel (0), noise added BEFORE the 0.25 scale '
                 '(mjlab order compute -> noise -> clip -> scale)',
  elements=JOINTS, rate='50 Hz, sampled at the control tick (sim latency 0)',
  computation=f'measured_joint_vel ({SRC}/mdp/lab20261130.py:200-203); scale applied by the observation manager '
              f'({MJLAB}/managers/observation_manager.py:346-356)',
  noise_note='train: + U(-0.05, 0.05) rad/s before scaling (= +/-0.0125 in obs units; verified '
             f"{rt['joint_obs_noise_train']['joint_vel_obs_div_0.25_minus_true_rad_s']}). play: none.")

cam_t, cam_p = rt['camera_age_train'], rt['camera_age_play']


def _budget(f_hz):
  period = 1000.0 / f_hz
  return {'capture_hz': f_hz, 'frame_period_ms': round(period, 1),
          'age_range_ms': f'D .. D + {period:.1f}', 'age_mean_ms': f'D + {period / 2:.1f}',
          'D_max_for_max_age_le_80ms': round(80.0 - period, 1), 'D_for_mean_age_44ms': round(44.0 - period / 2, 1),
          'L_extra_beyond_20ms_for_max_age_le_80ms': round(80.0 - period - 20.0, 1),
          'L_extra_beyond_20ms_for_mean_age_44ms': round(44.0 - period / 2 - 20.0, 1),
          'whole_band_inside_20_80ms_possible': bool(period <= 60.0),
          'D_range_keeping_whole_band_inside_20_80ms': ([20.0, round(80.0 - period, 1)] if period <= 60.0 else None)}


latency_budget = {
  'trained_band': 'age of the pen value at the policy input, nominal camera (no dropout): 20, 40, 60 or 80 ms '
                  f"(1-4 ticks), measured mean {cam_p['age_ms_mean']:.1f} ms in play",
  'sim_model': 'on a capture tick c (every 3 or 4 ticks, 15 Hz, random phase) the camera latches the true pose of tick '
               'c-1 and holds it; at tick n the age is (n - c + 1) ticks. The latched exposure is always tick-aligned, '
               'so the hold part takes only the values 0/20/40/60 ms (mean 1.2 ticks = 24 ms): mean age = 20 + 24 = '
               '44 ms, max 80 ms. Equivalently: a fixed 20 ms latency plus the 15 Hz hold.',
  'hardware_model': 'the camera exposes at t_e (free-running, any phase relative to the 50 Hz loop); the pose is '
                    'usable by the controller at t_e + D, D = end-to-end exposure-to-usable latency (exposure/readout, '
                    'USB/driver, detection + PnP, message transport). A tick at time t uses the newest usable pose, so '
                    'age = D + w, where w = time since that pose became usable is uniform on [0, T), T = 1/f. Age range '
                    'D .. D+T, mean D + T/2.',
  'conditions': 'max age <= 80 ms (the trained maximum without dropouts) needs D <= 80 - T; mean age = 44 ms (the '
                'trained mean) needs D = 44 - T/2. L = D - 20 ms is the extra latency beyond the modelled 1-tick lag.',
  'shift_view': 'tick-aligned approximation: extra latency L shifts the whole trained band to 20+L .. 80+L (mean 44+L), '
                'so at 15 Hz any L > 0 pushes the maximum past 80 ms. A free-running camera adds up to 6.7 ms to the '
                'maximum and 9.3 ms to the mean on top of that (T/2 = 33.3 ms vs the sim hold mean of 24 ms).',
  'by_capture_rate': [_budget(15.0), _budget(30.0), _budget(60.0)],
  'conclusion': 'At 15 Hz the hardware band is 66.7 ms wide, wider than the trained 60 ms band, so it cannot fit inside '
                '20..80 ms for any D; staying at or below 80 ms needs D <= 13.3 ms (L <= -6.7 ms) and matching the '
                'trained mean needs D = 10.7 ms, both shorter than the modelled 20 ms, i.e. not realistic for a USB '
                'camera pipeline. Example: D = 40 ms at 15 Hz gives ages 40..107 ms (mean 73 ms). At 30 Hz, D in '
                '20..46.7 ms keeps the whole band inside 20..80 ms and D = 27.3 ms matches the mean. Ages above 80 ms '
                'occurred in training only during dropouts (see measured_age_train).',
  'lab_log_caveat': 'penspin_deploy logs pen_age from a timestamp taken after cv2 read() returns '
                    '(perception/pen_perception/camera.py:78), so exposure, sensor readout and USB/driver time are '
                    'excluded: the logged pen_age is a LOWER bound of the true age and of D. Measure D once end to end '
                    '(blinking LED or a moving pen filmed next to a running clock).',
}

object_pose = term(
  'object_pose',
  source_on_hardware='PERCEPTION: the latest pen pose in the palm frame (right_palm_link): position of the pen body '
                     'origin (geometric centre = shaft midpoint) [m] and orientation (w, x, y, z) with body +X along '
                     'the shaft pointing to the A_top head. Convert to the 6 values with the formula below.',
  frame='palm (right_palm_link body frame; see palm_frame)', units='m (tanh-bounded)',
  representation='p_plus = pos + R(q)*(+0.10,0,0), p_minus = pos + R(q)*(-0.10,0,0); each of the 6 coordinates '
                 'mapped by 0.15*tanh(c/0.15). Order [p_plus.xyz, p_minus.xyz] (+X point first). Invariant to roll '
                 'about the shaft (unobserved) and to the quaternion sign; NOT invariant to swapping the pen ends (a '
                 'swap moves the shaft 180 deg; the training failure threshold is 60 deg).',
  elements=PTS,
  computation=f'StereoCaptureCameraModel ({SRC}/mdp/lab20261130.py:206-236) over ObjectPoseCameraModel '
              f'({SRC}/mdp/observations.py:193-351); true pose = object_pose_wrist_local ({SRC}/mdp/observations.py:35-44) '
              f'= subtract_frame_transforms(palm pos/quat, pen root pos/quat); points/bound observations.py:47-56,144-183',
  rate='15 Hz sample-and-hold inside a 50 Hz loop: a new value every 3 or 4 control ticks, random phase per episode',
  latency='1 control tick (20 ms) at capture, then held: observation age 1..4 ticks (20..80 ms, mean ~44 ms) without '
          'dropouts',
  hardware_latency_budget=latency_budget,
  measured_age_play=cam_p, measured_age_train=cam_t,
  measured_age_train_note='a 16-env x 300-tick sample with this policy; the dropout tail varies from run to run '
                          '(which envs reset changes the random draws)',
  noise_note='train (per episode): position bias U(-8, 8) mm per palm axis; orientation bias = rotation by '
             'U(-0.05, 0.05) rad about a random axis, left-multiplied in the palm frame (rotates the pen about its own '
             'centre); (per capture): position jitter U(-2, 2) mm per axis, orientation jitter U(-0.015, 0.015) rad '
             'about a random axis; dropout: enter 0.03 / continue 0.78 / max 40 ticks (the last frame is held and '
             'ages). Bias/jitter are frozen during a 15 Hz hold. play: bias, jitter and dropout 0; the 1-tick lag and '
             'the 15 Hz hold remain.')

last_action = term(
  'last_action',
  source_on_hardware='internal controller state: the raw 16-D policy output of the previous tick (before scale, clip '
                     'and EMA); zeros on the first tick after reset / entering HOLD',
  frame='action space, policy joint order', units='raw policy units (dimensionless; 0.5 rad per unit before clipping)',
  representation='SingleHandResidualEMAAction.raw_action', elements=JOINTS, rate='50 Hz',
  computation=f'mjlab last_action(action_name="joint_pos") ({MJLAB}/envs/mdp/observations.py:80-83)',
  noise_note='none')

critic = [{'index': t['index'], 'name': t['name'], 'slice': t['slice'], 'dim': t['dim'], 'function': t['function']}
          for t in rt['observation_manager_play']['critic']['terms']]

srv = rt['servo_profile']
joints = []
for j in rt['joint_table']:
  joints.append({k: j[k] for k in (
    'index', 'training_joint', 'lab_joint', 'joint_mapping_json_name', 'orca_core_id', 'servo_id', 'lab_rad_per_tick',
    'lab_offset_rad', 'lab_usable_ticks', 'model_joint_range_rad_mjcf_original', 'model_joint_range_rad_used',
    'target_clamp_range_rad', 'calibration_dr_scale_pct', 'calibration_dr_offset_rad', 'calibration_dr_anchor_rad',
    'reference_qpos_frame0_rad', 'reference_qpos_min_max_rad', 'policy_target_min_max_rad_play_rollout')})

clamp = rt['clamp_activity_play']
ref_clamp = rt['reference_vs_clamp']
mismatches = json.loads((DOCS / 'tools' / 'deploy_guide_comparison.json').read_text())
track = rt['verification_play_rollout']['tracking_summary']

policy_io = {
  'schema': 'orcahand_pen_spin_policy_io:1',
  'generated': rt['generated'],
  'generated_by': ['docs/tools/dump_io.py (runtime measurement)', 'docs/tools/build_policy_io.py (this file)'],
  'policy': {
    'checkpoint': {**ck, 'path': f"../policy/{ck['file']}",
                   'path_note': 'relative to this docs folder: the released checkpoint in the policy/ folder of this '
                                'release',
                   'training_run_path': f"carc_checkpoints/runpod/{ck['run']}/{ck['file']} (internal, not shipped; "
                                        'provenance only; byte-identical to the released file, same sha256)'},
    'task': rt['task'],
    'reference': f'{REFERENCE_NAME}: Wuji official pen-spin dataset clip 02_continuous_single_axis/clip_002 (MediaPipe '
                 'hand landmarks + pen pose, 658 frames at 50 Hz) retargeted to OrcaHand v1, refitted to the joint '
                 'ranges measured on the lab hand on 2026-11-30, V3 "v3n" variant (trimmed at source frame 92 = 1.84 s, '
                 'retimed x1.228 to the measured servo speed/acceleration budget, 695 frames), sliced at v3n frame 64 '
                 '(source 0.818 s after the trim) = "v3n8", 631 frames. It is NOT a lab recording: "20261130" in names '
                 'is the date of the lab hardware measurements.',
    'history': 'v3n trained from scratch for 7500 iterations on OrcaHandV1_PenSpin_Lab20261130v3n_Clip2_DR (CARC V100); '
               'fine-tuned 2500 iterations (7500 -> 10000) on OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR with '
               'env.commands.motion.first_frame_hold_prob=0.4 (RunPod A40, run 2026-12-03_10-32-53_ftA; '
               '../policy/params/agent.yaml and ../policy/params/env.yaml record its configuration). An internal '
               'ftA 9500 build (never published) came from the same run with the same params.',
    'selection': {
      'note': 'quoted from the release\'s large-sample GPU evaluation from source 0.8 s (summaries in ../eval/; not '
              're-measured here)',
      'stress_full_dr_plus_disturbances_2048_episodes': 'success 47.0 % [44.9, 49.2], tied best with ftA 9000 and '
                                                         'ft0 8500; v3n 7500 (before fine-tuning) 38.7 %',
      'dr_only_no_disturbances_1024_episodes': 'success 89.6 % +/- 1.9 (best group, start-hold failures 0.1 %); '
                                               'v3n 7500 78.1 %',
      'nominal_play': 'completes the clip',
      'failure_modes': 'failures cluster in the 1 s start hold under pushes (~35 % of stress episodes, mostly '
                       'disturbance-driven) and at source 5.75-7.0 s (fast shaft rotation, mostly shaft-axis errors)',
      'training_stability': 'occasional numerically exploding episodes caused value-loss blow-ups and policy collapses '
                            '(ftA collapsed at 11666 and recovered; ft0 at 11760 and ftB2k at 13219 did not recover; '
                            'ftB2k also collapsed at 9962 and recovered); ftA 10000 precedes ftA\'s minor event at '
                            '10147. When the pen is lost, the physics often also trips the "unstable" termination in '
                            'the same step.',
    },
    'network': 'rsl_rl MLPModel actor: 127 -> 1024 -> 512 -> 256 -> 32 (ELU), reshaped [2, 16]; the deterministic '
               'action is the first row (Gaussian mean); clip_actions = None (raw output is unbounded)',
    'input_normalization': rt['normalizer']['formula'] + '; feed the RAW 127-D observation, the normalizer is part '
                           'of the actor weights',
    'normalizer_std': {k: rt['normalizer'][k] for k in (
      'per_term_std_median', 'object_pose_mean', 'object_pose_std', 'joint_pos_std', 'joint_vel_std',
      'joint_pos_std_deg', 'joint_pos_norm_units_per_deg', 'object_pose_norm_units_per_mm')},
    'versions': rt['versions'],
  },
  'conventions': {
    'units': 'SI: metres, radians, seconds; joint velocity rad/s before the 0.25 scale',
    'quaternion': 'scalar-first (w, x, y, z), Hamilton product, MuJoCo/mjlab convention; verified against CPU MuJoCo '
                  'mj_kinematics',
    'quaternion_sign': {**rt['quaternion_sign'],
                        'rule': 'the sign is NOT canonical across files: rollouts/ stores w >= 0, demonstration/ and docs/ '
                                'keep the raw sign. q and -q are the same rotation; compare rotations or shaft axes, '
                                'never quaternion components.'},
    'rotation_semantics': 'q maps body-frame vectors into the parent frame: v_parent = R(q) v_body',
    'joint_angles': 'MuJoCo qpos of the official OrcaHand v1 MJCF (orcahand_description v1, joint ref included); the '
                    'lab joint_mapping.json converts servo ticks to exactly this coordinate. NOT orca_core degrees.',
    'joint_order': JOINTS,
    'joint_order_lab_names': [LAB[j] for j in JOINTS],
    'joint_names': 'training_joint = MJCF name (right_fingerN_jointM). lab_joint = the short lab / orca_core name '
                   '(thumb_mcp, ..., pinky_pip) used throughout this release; joint_mapping.json and profile.json spell '
                   'the same joint with a "right_" prefix (joint_mapping_json_name, e.g. right_thumb_mcp).',
    'frames': {
      'world': 'simulation world, z up, gravity (0, 0, -9.81). Only used to place the fixed palm; nothing in the '
               'policy observation is expressed in world.',
      'palm': 'right_palm_link (see palm_frame); every Cartesian quantity in the observation is in this frame',
      'pen': 'body "cube" of the pen asset (see pen)',
    },
  },
  'observation': {
    'dim': rt['observation_manager_play']['policy']['dim'], 'dtype': 'float32', 'group': 'policy',
    'concatenation': 'flat concatenation in term order; verified every tick of a full play rollout',
    'enable_corruption': {'train': rt['observation_manager_train']['policy']['enable_corruption'],
                          'play': rt['observation_manager_play']['policy']['enable_corruption']},
    'terms': [motion, joint_pos, joint_vel, object_pose, last_action],
    'critic_group_reference_only': {'dim': rt['observation_manager_play']['critic']['dim'], 'terms': critic,
                                    'note': 'privileged; not needed for deployment'},
  },
  'action': {
    'dim': 16, 'order': JOINTS, 'dtype': 'float32',
    'class': rt['action_class'], 'defined_at': rt['action_class_defined_at'],
    'config_train': rt['action_cfg_train'], 'config_play': rt['action_cfg_play'],
    'processing': [
      'residual = clip(0.5 * raw, -0.6, +0.6)                     [rad]',
      'ema = 0.5 * residual + 0.5 * ema_prev                      (ema = 0 after reset / entering HOLD)',
      'target = reference_qpos[frame] + ema                       (frame = the frame shown in THIS tick\'s observation)',
      'target = clip(target, target_clamp_range_rad lo, hi)        (profile.json command_range_rad, per joint; NOT the '
      'MJCF ctrlrange)',
      'servo goal [ticks] = round((target - offset_rad) / rad_per_tick)   (lab mapping; sim quantizes the same way)',
    ],
    'processing_cited': f'{SRC}/mdp/actions.py:49-67 (residual, EMA, target), {SRC}/mdp/lab20261130.py:178-180 (clamp), '
                        f'{SRC}/mdp/lab20261130.py:129-131 (tick quantization in the servo)',
    'training_only': 'action masking: with probability 0.06*curriculum per tick, 3 random joints keep the previous '
                     'target for 1..5 ticks. encoder_bias is 0 (the event is removed in this task).',
    'target_hold': 'one target per 20 ms control tick, held over the 4 physics substeps; no interpolation, filtering or '
                   'rate limiting other than the servo itself',
    'clamp_activity_play_rollout': {**clamp, 'per_joint_lab_names': {LAB[j]: v for j, v in clamp['per_joint'].items()},
                                    'note': 'share of the 680 ticks of the nominal play rollout (golden_trace_play.npz) '
                                            'with the target within 1e-5 rad of the clamp, and with |0.5*raw| >= 0.6 '
                                            '(residual clip hit). Same tolerance as rollouts/summary.json.'},
    'reference_vs_clamp': {**ref_clamp,
                           'per_joint_share_on_boundary_lab_names': {LAB[j]: v for j, v in
                                                                     ref_clamp['per_joint_share_on_boundary'].items()},
                           'note': 'the reference itself sits ON the clamp boundary for these joints (within 1e-6 rad) '
                                   'and never goes beyond it; the residual of ~1e-8 rad is float32 rounding of the clip, '
                                   'not a violation'},
    'servo_model': {
      'class': rt['servo_class'], 'defined_at': rt['servo_class_defined_at'], 'profile': srv,
      'runtime_play': rt['servo_runtime_play'],
      'description': 'goal clamped to the command range and quantized to encoder ticks -> pure delay (nominal 45 ms, '
                     'train U{30..70} ms in 5 ms physics steps, drawn per episode) -> backlash (5 ticks, scaled U(0,1) per '
                     'world in train) and deadband (3 ticks) -> trapezoidal profile (1900 ticks/s x U(0.85,1.15), '
                     '5000 ticks/s^2 x U(0.8,1.2)) -> MuJoCo position actuator ctrl (clamped to the model range)',
      'measured_step_response_play': rt['servo_step_response_play'],
    },
  },
  'timing': {
    **rt['sim'],
    'control_rate_hz': 50.0, 'reference_fps': 50.0,
    'reference': {'clip': 'v3n8 clip_002', 'frames': rt['clip_npz']['frames'],
                  'duration_s': rt['clip_npz']['frames'] / 50.0,
                  'span_first_to_last_frame_s': (rt['clip_npz']['frames'] - 1) / 50.0,
                  'duration_note': '631 frames at 50 fps, one frame per 20 ms tick: 12.62 s of frames; the span from '
                                   'the first to the last frame is 12.60 s',
                  'file': rt['clip_npz']['path'], 'sha256': rt['clip_npz']['sha256'],
                  'origin': REFERENCE_NAME + '; v3n frames 64..694 (v3n = clip_002 trimmed at source frame 92 = 1.84 s '
                            'and retimed x1.228). Source time after the trim = source_frame/50 - 1.84: 0.818 s at frame '
                            '0, 11.30 s at frame 630; source frames advance 0.30-1.00 per tick (per-frame mapping in '
                            '../demonstration/)'},
    'tick_order': [
      '1. the policy reads obs[n] (state at t_n, reference frame f_n)',
      '2. target[n] = clip(ref_qpos[f_n] + EMA(clip(0.5*raw[n])))',
      '3. 4 physics substeps of 5 ms with the servo model (target held)',
      '4. terminations / tracking metrics on the post-physics state, still against f_n',
      '5. reference time step += 1 (f_{n+1})',
      '6. obs[n+1] computed after the physics (camera term updates its history; 15 Hz latch)',
    ],
    'frame_index_play': 'play reset: frame 0 is observed on ticks 0..49 (50 ticks = 1.0 s); ticks 0..48 have '
                        'time_steps < 0 (HOLD), tick 49 is frame 0 with time_steps 0 (= the deploy\'s first POLICY '
                        'tick); frame k at tick 49 + k; frame 630 at tick 679; the episode ends after the action of tick '
                        '679 (reference_end: time_steps + 1 >= 631): 680 ticks = 13.6 s. obs tick n shows frame '
                        'clamp(n - 49, 0, 630); time_steps = n - 49.',
    'frame_index_train': '40 % of resets set time_steps = -k with k ~ U{25..150}: frame 0 is then observed for k ticks '
                         '(0.5..3.0 s), of which k-1 have time_steps < 0 (the deploy HOLD equivalent: 0.48..2.98 s). '
                         '60 % start at a frame s drawn by adaptive sampling (0.5 s bins, 20 % uniform mix): state '
                         'written at frame s, the first observation already shows frame s+1.',
    'reference_semantics': 'the reference in obs[n] is the target for the coming 20 ms step: the residual of tick n is '
                           'added to that same frame',
    'start_state_play': rt['verification_play_rollout']['reset_state'],
    'command_cfg_train': rt['command_cfg_train'], 'command_cfg_play': rt['command_cfg_play'],
    'reset_noise_train': rt['reset_to_reference_state_params_train'],
  },
  'pen': {
    'body': 'object/cube (asset wuji_mjlab/assets/objects/aruco_pen250/xmls/pen_tracking.xml, identical to the team '
            'branch models/pen/assets/pen_tracking.xml)',
    'frame': 'origin at the geometric centre (shaft midpoint, between the two head centres); +X along the shaft toward '
             'the A_top head; Y/Z: the head box axes (unobserved by the policy)',
    'geometry_play': geo['pen_geometry_play'],
    'dimensions_play': rt['pen_dimensions_play'], 'dimensions_train_dr': rt['pen_dimensions_train'],
    'mass_play_kg': 0.030,
    'train_dr_other': 'mass x[0.4, 1.6] (pseudo-inertia); COM offset +/-4 cm along the shaft, +/-0.5 mm radial; the '
                      'body origin stays at the geometric centre for every drawn length',
    'observed_points': 'p_plus/p_minus at +/-0.10 m along +X for every pen length (7 mm inboard of the 250 mm pen\'s '
                       'head centres)',
  },
  'palm_frame': {
    'body': 'robot/right_palm_link = upstream MJCF body right_palm (orcahand_right.mjcf), made the root; same frame as '
            'the lab cameras.json T_cam_from_palm ("MuJoCo right_palm body frame") and the team wrist_tag.yaml',
    'axes': '+X from the index toward the pinky (ulnar), +Y out of the palm face (palmar normal; the pen is held at '
            'y = +5..9 cm), +Z distal (toward the finger bases)',
    'origin': 'right_palm body origin: ~3.9 cm distal of the (dropped) wrist hinge, see upstream_wrist_joint_in_palm_frame',
    **{k: geo[k] for k in ('palm_world_pose_wxyz', 'R_world_from_palm_row_major', 'R_world_from_palm_note',
                           'palm_axes_in_world', 'gravity_unit_vector_in_palm_frame',
                           'palm_plus_y_angle_from_vertical_up_deg', 'palm_plus_z_angle_below_horizontal_deg',
                           'palm_landmarks_in_palm_frame_m', 'upstream_wrist_joint_in_palm_frame',
                           'wrist_tag_site_in_palm')},
    'gravity_note': 'gravity in the palm frame (0.0383, -0.9750, 0.2188): the palm faces up, palm +Y is 12.8 deg from '
                    'vertical-up and the fingers (palm +Z) point 12.6 deg below horizontal. These are the palm-frame '
                    'axis angles (what an IMU or level on the palm measures). The v3n8 reference was contact-repaired '
                    'in simulation under this gravity direction (the Wuji fixed-wrist mount); the palm is fixed (no '
                    'wrist action).',
  },
  'start_pose': {
    'reference_qpos_frame0_rad': geo['reference_qpos_frame0_rad'],
    'reference_pen_pose_palm_frame0_wxyz': geo['reference_pen_pose_palm_frame0_wxyz'],
    'reference_pen_shaft_dir_palm_frame0': geo['reference_pen_shaft_dir_palm_frame0'],
    'reference_pen_center_palm_range_m': geo['reference_pen_center_palm_range_m'],
    'reference_axis_point_abs_max_m': geo['reference_axis_point_abs_max_m'],
    'tanh_compression_at_that_max': geo['reference_axis_point_tanh_compression_at_max'],
  },
  'joints': joints,
  'verification': rt['verification_play_rollout'],
  'nominal_tracking_note': f"nominal play rollout of ftA 10000, median pen-centre error "
                           f"{track['median_eval_pos_err_cm']:.2f} cm and shaft-axis error "
                           f"{track['median_eval_axis_err_deg']:.2f} deg ({track['definition']})",
  'team_deploy_guide_comparison': mismatches,
  'files': {
    'golden_trace_play.npz': 'per-tick play rollout of this policy (obs, raw, ema, target, qpos, qvel, true and observed '
                             'pen pose, camera age, frame, time_step, eval_* tracking errors; key descriptions in its '
                             '"notes" entry); the input/output reference for a deployment stack',
    'reference_command_v3n8_clip_002.npz': 'per-frame motion command (631 x 73), reference_qpos, object_pose_local '
                                           '(palm-frame pen pose, wxyz, raw sign), link_pos_local, fps; checkpoint '
                                           'independent',
    'tools/dump_io.py': 'regenerates tools/dump_io_runtime.json and golden_trace_play.npz from the running environment; '
                        'rebuilds and compares reference_command_v3n8_clip_002.npz',
    'tools/build_policy_io.py': 'builds this file', 'tools/obs_builder_reference.py': 'numpy-only observation and action '
                                                                                       'reference with a self-test',
    'tools/deploy_guide_comparison.json': 'the team deploy-guide comparison (team_deploy_guide_comparison)',
    'SHA256SUMS': 'sha256 of every file in this folder',
  },
}
(DOCS / 'policy_io.json').write_text(json.dumps(policy_io, indent=1) + '\n')
print('wrote', DOCS / 'policy_io.json')
