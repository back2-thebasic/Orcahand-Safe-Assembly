"""Smoke test after apply_overlay.sh: build OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR from a training workspace,
load the released ftA 10000 actor and run one nominal play-config episode on CPU.

Checks, in order (each prints PASS / FAIL / SKIP; exit status 1 if any FAIL):
  1. import    wuji_mjlab is imported from <workspace> (not from another install) and the task is registered.
     handoff   every file of the team's HANDOFF_MANIFEST.json is as shipped, except the 2 files the overlay replaces
               (they must hold the overlay's bytes). The team's verify_handoff.py stops at those 2 files.
  2. data     the play env loads the v3n8 clip from <workspace> (631 frames, sha256 b2367333...).
  3. config    (--env-yaml, default ../policy/params/env.yaml) the TRAINING env config built here with the ftA
               override env.commands.motion.first_frame_hold_prob=0.4 is identical to the run's params/env.yaml,
               apart from the absolute workspace prefix of recipe_path / clips_root (the 3 fields the launcher
               fills in at run time, seed and scene.terrain.num_envs / env_spacing, are filled in the same way).
  4. episode   one play-config episode (seed --seed): 1 s hold of frame 0 (ticks 0..48), frame k at tick 49+k,
               680 ticks; PASS if it ends at tick 679 by the reference_end time-out and no failure termination fired.
  5. compare   (--compare, default ../rollouts/nominal_seed7.npz) the tick-0 observation must equal the trace's
               (it does not depend on the policy). If the trace was made with the same checkpoint, every tick's
               observation and action are compared too.

Usage (any working directory; quote paths that contain spaces):
  python smoke_test.py --workspace <.../orcahand_training_workspace>
  python smoke_test.py --workspace <ws> --ckpt <model_10000.pt> --compare <trace.npz> --save /tmp/smoke.npz
  python smoke_test.py --workspace <ws> --torchscript ../policy/actor_torchscript.pt
Needs the training Python environment (mjlab 1.6, rsl_rl 5.4.2, torch, mujoco 3.11, pyyaml). It does not need
the workspace to be pip-installed: <workspace>/tasks/reorient/wuji-mjlab/src is put first on sys.path. About
1-2 min on a laptop CPU.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent
TASK = 'OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR'
FTA_OVERRIDES = ['env.commands.motion.first_frame_hold_prob=0.4']   # tag ftA in cloud/run_ft.sh (internal, not shipped; provenance only)
CLIP_SHA256 = 'b23673335dd2d37023618ea41760d1c37284c0ab0fcff103390a46997adefd74'
WUJI_REL = Path('tasks/reorient/wuji-mjlab')


def first_existing(*paths):
  return next((p for p in paths if p.is_file()), None)


ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--workspace', type=Path, required=True,
                help='training workspace root (the directory that contains tasks/reorient/wuji-mjlab)')
ap.add_argument('--ckpt', type=Path, default=first_existing(RELEASE / 'policy/model_10000.pt'),
                help='rsl_rl checkpoint (default: ../policy/model_10000.pt)')
ap.add_argument('--torchscript', type=Path, default=None,
                help='use this TorchScript actor (raw 127-D obs -> 16 actions, normaliser inside) instead of --ckpt')
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--compare', type=Path, default=first_existing(RELEASE / 'rollouts/nominal_seed7.npz'),
                help='trace to compare with: rollouts/*.npz (obs_raw, action_raw) or docs/golden_trace_play.npz '
                     '(obs, raw); "none" to skip')
ap.add_argument('--env-yaml', type=Path, default=first_existing(RELEASE / 'policy/params/env.yaml'),
                help='params/env.yaml of the training run; "none" to skip')
ap.add_argument('--save', type=Path, default=None, help='write this run as npz (obs_raw, action_raw, ...)')
ap.add_argument('--same-policy', action='store_true',
                help='compare every tick with --compare even when the trace cannot be matched to this checkpoint '
                     '(use with --torchscript, whose file has no iteration / checkpoint sha256)')
ap.add_argument('--threads', type=int, default=8)
args = ap.parse_args()
if args.compare is not None and str(args.compare) == 'none':
  args.compare = None
if args.env_yaml is not None and str(args.env_yaml) == 'none':
  args.env_yaml = None

WS = args.workspace.resolve()
WUJI = WS / WUJI_REL
SRC = WUJI / 'src'
if not (SRC / 'wuji_mjlab').is_dir():
  sys.exit(f'not a training workspace root (missing {WUJI_REL}/src/wuji_mjlab): {WS}')
if args.torchscript is None and (args.ckpt is None or not args.ckpt.is_file()):
  sys.exit('no checkpoint: pass --ckpt <model_10000.pt> or --torchscript <actor_torchscript.pt>')

tmp = Path(tempfile.gettempdir())
os.environ.setdefault('MPLCONFIGDIR', str(tmp / 'mpl'))
os.environ.setdefault('WARP_CACHE_PATH', str(tmp / 'warp'))
os.chdir(WUJI)
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import wuji_mjlab  # noqa: E402
import wuji_mjlab.tasks  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import list_tasks, load_runner_cls  # noqa: E402
from wuji_mjlab.tasks.pen_spin.mdp.observations import object_position_error, object_shaft_direction_error  # noqa: E402
from wuji_mjlab.utils.task_cfg_utils import prepare_task_cfgs  # noqa: E402

torch.set_num_threads(args.threads)
RESULTS: list[tuple[str, str, str]] = []


def report(name, ok, msg):
  status = 'SKIP' if ok is None else ('PASS' if ok else 'FAIL')
  RESULTS.append((name, status, msg))
  print(f'[{status}] {name}: {msg}', flush=True)


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


print(f'workspace: {WS}')
print(f'python {sys.version.split()[0]}, torch {torch.__version__}, numpy {np.__version__}')

# ------------------------------------------------------------------------------------------- 1. import
foreign = sorted({str(Path(m.__file__).resolve()) for n, m in list(sys.modules.items())
                  if n.split('.')[0] == 'wuji_mjlab' and getattr(m, '__file__', None)
                  and not Path(m.__file__).resolve().is_relative_to(SRC)})
registered = TASK in list_tasks()
report('import', not foreign and registered,
       f'wuji_mjlab from {Path(wuji_mjlab.__file__).resolve().parent}; '
       + (f'{len(foreign)} module(s) from elsewhere: {foreign[:3]}; ' if foreign else '')
       + f'task registered: {registered}')
if not registered:
  sys.exit('task not registered: run apply_overlay.sh on this workspace first')

# ------------------------------------------------------------------------------------------- 1b. handoff
# The team's verify_handoff.py stops at the first file the overlay replaces. Check the same manifest here and
# accept exactly those files when they hold the overlay's bytes (OVERLAY_FILES.tsv).
manifest = WS / 'HANDOFF_MANIFEST.json'
if manifest.is_file():
  overlay_sha = {}
  for line in (HERE / 'OVERLAY_FILES.tsv').read_text().splitlines():
    if line and not line.startswith('#'):
      action, _group, sha, _bytes, _base, path = line.split('\t')
      overlay_sha[path] = sha
  ok_n, replaced, bad = 0, [], []
  for name, e in json.loads(manifest.read_text())['files'].items():
    p = WS / name
    if not p.is_file():
      bad.append(f'missing {name}')
      continue
    h = sha256(p)
    if p.stat().st_size == e['bytes'] and h == e['sha256']:
      ok_n += 1
    elif overlay_sha.get(name) == h:
      replaced.append(name)
    else:
      bad.append(f'different {name}')
  report('handoff', not bad, f'HANDOFF_MANIFEST.json: {ok_n} files as shipped, {len(replaced)} replaced by the overlay '
         f'({", ".join(Path(r).name for r in replaced)}), {len(bad)} missing/different {bad[:5]}')
else:
  report('handoff', None, 'no HANDOFF_MANIFEST.json in the workspace root')

# ------------------------------------------------------------------------------------------- 3. config
if args.env_yaml is not None:
  def train_yaml(overrides):
    cfg, agent = prepare_task_cfgs(TASK, list(overrides), play=False)
    # Three fields of params/env.yaml are written at run time, not by the task code: the train launcher sets
    # env.seed = agent.seed (42), and mjlab's Scene constructor copies scene.num_envs / scene.env_spacing into
    # scene.terrain before train_rsl_rl.py dumps the config. Reproduce exactly that, nothing else.
    cfg.seed = agent.seed
    cfg.scene.terrain.num_envs = cfg.scene.num_envs
    cfg.scene.terrain.env_spacing = cfg.scene.env_spacing
    return yaml.dump(asdict(cfg), sort_keys=False)

  def strip_prefix(text):
    rp = next(line for line in text.splitlines() if line.strip().startswith('recipe_path:')).split(':', 1)[1].strip()
    root = rp.split(str(WUJI_REL))[0]
    return text.replace(root, '<WORKSPACE>/'), root

  def yaml_diff(ref_text, here_text):
    return list(difflib.unified_diff(ref_text.splitlines(), here_text.splitlines(), 'params/env.yaml',
                                     'this workspace', lineterm='', n=1))

  ref_n, ref_root = strip_prefix(args.env_yaml.read_text())
  here_n, here_root = strip_prefix(train_yaml(FTA_OVERRIDES))
  diff = yaml_diff(ref_n, here_n)
  plain = [d.strip() for d in yaml_diff(ref_n, strip_prefix(train_yaml([]))[0])
           if d[:1] in '+-' and not d.startswith(('+++', '---'))]
  report('config', not diff, (f'training env config with {FTA_OVERRIDES} identical to {args.env_yaml.name} '
                              f'({len(ref_n.splitlines())} lines; workspace prefix {ref_root!r} -> {here_root!r}); '
                              f'without the override it differs in: {plain}')
         if not diff else f'{sum(1 for d in diff if d[:1] in "+-") - 2} differing lines:\n' + '\n'.join(diff[:80]))
else:
  report('config', None, 'no --env-yaml')

# ------------------------------------------------------------------------------------------- 2 + 4. episode
env_cfg, agent_cfg = prepare_task_cfgs(TASK, [], play=True)
env_cfg.commands['motion'].debug_vis = False
env_cfg.scene.num_envs = 1
env_cfg.seed = args.seed
t0 = time.time()
env = ManagerBasedRlEnv(cfg=env_cfg, device='cpu')
venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
motion = env.command_manager.get_term('motion')
L = int(motion.trajectory_lengths[0])
recipe = Path(motion.cfg.recipe_path).resolve()
clip = Path(motion.cfg.clips_root).resolve() / 'orcahand_v1_lab20261130_v3n8/clip_002.npz'
data_ok = recipe.is_relative_to(WS) and clip.is_file() and sha256(clip) == CLIP_SHA256 and L == 631
report('data', data_ok, f'{L} frames from {clip.relative_to(WS) if clip.is_relative_to(WS) else clip}; '
       f'recipe {recipe.name}; clip sha256 {sha256(clip)[:16] if clip.is_file() else "missing"}')

if args.torchscript is not None:
  actor = torch.jit.load(str(args.torchscript), map_location='cpu').eval()
  policy = lambda o: actor(o['policy'])  # noqa: E731
  policy_label, ckpt_sha, ckpt_iter = args.torchscript.name, sha256(args.torchscript), None
else:
  runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(venv, asdict(agent_cfg), device='cpu')
  runner.load(str(args.ckpt), load_cfg={'actor': True}, strict=True, map_location='cpu')
  policy = runner.get_inference_policy(device='cpu')
  ckpt_sha = sha256(args.ckpt)
  ckpt_iter = int(torch.load(str(args.ckpt), map_location='cpu', weights_only=False)['iter'])
  policy_label = f'{args.ckpt.name} (iteration {ckpt_iter}, sha256 {ckpt_sha[:16]})'
print(f'policy: {policy_label}')

env.reset(seed=args.seed)
obs = venv.get_observations()
rows = {k: [] for k in ('ref_step', 'obs_raw', 'action_raw', 'pos_err_cm', 'axis_err_deg')}
terms, end_tick = {}, None
for k in range(L + 300):
  rows['ref_step'].append(int(motion.time_steps[0]))
  rows['obs_raw'].append(obs['policy'][0].detach().to(torch.float64).numpy().copy())
  rows['pos_err_cm'].append(float(torch.linalg.norm(object_position_error(env), dim=-1)[0]) * 100)
  rows['axis_err_deg'].append(float(torch.rad2deg(object_shaft_direction_error(env).reshape(-1)[0])))
  with torch.no_grad():
    a = policy(obs)
  rows['action_raw'].append(a[0].detach().to(torch.float64).numpy().copy())
  obs, _, dones, _ = venv.step(a)
  if bool(dones[0]):
    tm = env.termination_manager
    terms = {n: (bool(tm.get_term(n)[0]), bool(tm.get_term_cfg(n).time_out)) for n in tm.active_terms}
    end_tick = k
    break
env.close()
arr = {k: np.asarray(v) for k, v in rows.items()}
fired = [n for n, (v, _) in terms.items() if v]
failures = [n for n, (v, to) in terms.items() if v and not to]
hold = int((arr['ref_step'] < 0).sum())
moving = arr['ref_step'] >= 0
over = np.flatnonzero(moving & ((arr['pos_err_cm'] > 5.0) | (arr['axis_err_deg'] > 60.0)))
ok = end_tick == L - 1 + hold and not failures and 'reference_end' in fired
report('episode', ok,
       f'{end_tick + 1 if end_tick is not None else "no end within"} ticks ({hold} hold ticks, frame 0 at tick {hold}), '
       f'ended by {fired or "nothing"} (active terms: {list(terms)})'
       f'{"; FAILURE terms: " + str(failures) if failures else ""}; '
       f'pen vs reference at the observation instant of each POLICY tick (ref_step >= 0): position error '
       f'median {np.median(arr["pos_err_cm"][moving]):.2f} cm, max {arr["pos_err_cm"][moving].max():.2f} cm; '
       f'shaft-axis error median {np.median(arr["axis_err_deg"][moving]):.1f} deg, '
       f'max {arr["axis_err_deg"][moving].max():.1f} deg; ticks over 5 cm or 60 deg: {len(over)}; '
       f'{time.time() - t0:.0f} s wall')

# ------------------------------------------------------------------------------------------- 5. compare
if args.compare is not None:
  ref = np.load(args.compare, allow_pickle=False)
  if 'obs_raw' in ref.files:
    r_obs, r_act = ref['obs_raw'], ref['action_raw']
    meta = json.loads(str(ref['meta'])) if 'meta' in ref.files else {}
    r_sha, r_iter, r_seed = meta.get('checkpoint_sha256'), meta.get('checkpoint_iteration'), meta.get('seed')
  else:
    r_obs, r_act = ref['obs'], ref['raw']
    r_sha = str(ref['checkpoint_sha256']) if 'checkpoint_sha256' in ref.files else None
    r_iter, r_seed = None, None
  same_policy = args.same_policy or ((r_sha == ckpt_sha) if r_sha else (r_iter is not None and r_iter == ckpt_iter))
  d0 = float(np.abs(r_obs[0] - arr['obs_raw'][0]).max())
  msg = f'{args.compare.name}: tick-0 obs max |diff| {d0:.2e}'
  ok = d0 < 1e-5
  if r_seed is not None and r_seed != args.seed:
    msg += f' (trace seed {r_seed}, this run seed {args.seed}: the camera phase differs)'
  if same_policy:
    n = min(len(r_obs), len(arr['obs_raw']))
    do = float(np.abs(r_obs[:n] - arr['obs_raw'][:n]).max())
    da = float(np.abs(r_act[:n] - arr['action_raw'][:n]).max())
    da5 = float(np.abs(r_act[:5] - arr['action_raw'][:5]).max())
    ok = ok and do < 1e-4 and da < 1e-4 and len(r_obs) == len(arr['obs_raw'])
    msg += (f'; same policy{" (--same-policy)" if args.same_policy else ""}: {n} ticks compared ({len(r_obs)} in trace, {len(arr["obs_raw"])} here), '
            f'obs max |diff| {do:.2e}, action max |diff| {da:.2e} (first 5 ticks {da5:.2e})')
  else:
    msg += (f'; trace made with another checkpoint ({r_sha[:16] + "..." if r_sha else "iteration " + str(r_iter)}), '
            'so only the tick-0 observation is compared')
  report('compare', ok, msg)
else:
  report('compare', None, 'no --compare trace')

if args.save is not None:
  args.save.parent.mkdir(parents=True, exist_ok=True)
  meta = dict(task=TASK, seed=args.seed, workspace=str(WS), policy=policy_label, checkpoint_sha256=ckpt_sha,
              checkpoint_iteration=ckpt_iter, end_tick=end_tick, terminations_fired=fired,
              generated_by='overlay/smoke_test.py')
  np.savez(args.save, meta=json.dumps(meta), **arr)
  print(f'saved {args.save}')

print()
for name, status, _ in RESULTS:
  print(f'  {status:4s}  {name}')
sys.exit(1 if any(s == 'FAIL' for _, s, _ in RESULTS) else 0)
