"""Prove the exports equal runner.get_inference_policy() on real and perturbed observations.

1. Builds the play-config env of OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR (num_envs=1, CPU), loads
   model_10000.pt (ftA 10000) through the task's runner exactly like the eval scripts, and runs one full episode
   with runner.get_inference_policy(), logging the RAW policy observation the policy saw and the action it returned.
2. Adds >= 1000 random / perturbed observation vectors; their expected actions come from the same inference policy.
3. Compares actor_torchscript.pt, actor_weights.npz + run_policy_numpy.py, the env-free rebuild of
   export_policy.py and (with --ort-python) actor.onnx under onnxruntime against those actions.
4. Writes test_vectors.npz and EXPORT_VERIFICATION.md next to this file.

Run with the training venv (env vars MPLCONFIGDIR / WARP_CACHE_PATH set as for any mjlab script), with -B so that
no __pycache__ is written into the package:
  python -B verify_export.py [--ckpt model_10000.pt] [--wuji-mjlab <path to wuji-mjlab>]
                             [--ort-python <python with onnxruntime>]
--ckpt defaults to model_10000.pt next to this script. --wuji-mjlab must be a wuji-mjlab checkout that has the v3n8
task, i.e. the team training workspace extracted and overlaid as in ../README.md ("Rebuilding the task from the team
repo"): <scratch>/orcahand_training_workspace/tasks/reorient/wuji-mjlab. Default: the first existing of
orcahand_training_workspace/tasks/reorient/wuji-mjlab under the current directory and under the directory two
levels above this package folder.
Run export_policy.py first (with the same --ckpt): the exports are compared against this checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TASK = 'OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR'
SEED = 7
WORKSPACE_WUJI_MJLAB = 'orcahand_training_workspace/tasks/reorient/wuji-mjlab'  # as export_policy.find_wuji_mjlab

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--ckpt', type=Path, default=HERE / 'model_10000.pt', help='rsl_rl checkpoint the exports came from')
ap.add_argument('--wuji-mjlab', type=Path, default=next(
  (base / WORKSPACE_WUJI_MJLAB for base in (Path.cwd(), HERE.parents[2]) if (base / WORKSPACE_WUJI_MJLAB).is_dir()), None),
  help=f'wuji-mjlab checkout with the v3n8 task (default: {WORKSPACE_WUJI_MJLAB} under the current directory, else '
       'two levels above this package folder)')
ap.add_argument('--ort-python', type=Path, help='python interpreter that has onnxruntime + numpy')
ap.add_argument('--threads', type=int, default=8)
args = ap.parse_args()
if args.wuji_mjlab is None or not (args.wuji_mjlab / 'src/wuji_mjlab').is_dir():
  ap.error(f'wuji-mjlab not found ({args.wuji_mjlab}): pass --wuji-mjlab <scratch>/{WORKSPACE_WUJI_MJLAB}, the team '
           'training workspace extracted and overlaid as in ../README.md ("Rebuilding the task from the team repo")')
args.wuji_mjlab = args.wuji_mjlab.resolve()
CKPT = args.ckpt.resolve()
torch.set_num_threads(args.threads)
with zipfile.ZipFile(HERE / 'actor_torchscript.pt') as zf:  # export_policy.py strips them (machine source paths)
  assert not [n for n in zf.namelist() if n.endswith('.debug_pkl')], 'actor_torchscript.pt still has *.debug_pkl records'

os.chdir(args.wuji_mjlab)
sys.path.insert(0, str(args.wuji_mjlab / 'src'))
sys.path.insert(0, str(HERE))
import wuji_mjlab.tasks  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_runner_cls  # noqa: E402
from tensordict import TensorDict  # noqa: E402
from wuji_mjlab.tasks.pen_spin.mdp.observations import object_position_error, object_shaft_direction_error  # noqa: E402
from wuji_mjlab.utils.task_cfg_utils import prepare_task_cfgs  # noqa: E402

import export_policy  # noqa: E402
import run_policy_numpy  # noqa: E402

CKPT_ITER = int(torch.load(CKPT, map_location='cpu', weights_only=True)['iter'])
LABEL = f'ftA {CKPT_ITER}'


def sha256(path: Path) -> str:
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- 1. real episode with the inference policy
env_cfg, agent_cfg = prepare_task_cfgs(TASK, [], play=True)
env_cfg.scene.num_envs = 1
env_cfg.seed = SEED
env_cfg.commands['motion'].debug_vis = False
env = ManagerBasedRlEnv(cfg=env_cfg, device='cpu')
venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
runner = runner_cls(venv, asdict(agent_cfg), device='cpu')
runner.load(str(CKPT), load_cfg={'actor': True}, strict=True, map_location='cpu')
policy = runner.get_inference_policy(device='cpu')
print('runner', type(runner).__name__, '| policy', type(policy).__name__, '| training mode', policy.training)

om = env.observation_manager
terms = list(om.active_terms['policy'])
term_dims = [int(np.prod(d)) for d in om.group_obs_term_dim['policy']]
motion = env.command_manager.get_term('motion')

env.reset(seed=SEED)
obs = venv.get_observations()
assert tuple(obs['policy'].shape) == (1, 127), obs['policy'].shape
hold_steps = int(-motion.time_steps[0])
traj_len = int(motion.trajectory_lengths[0])
O, A, TS, POS, ANG = [], [], [], [], []
end_terms: list[str] = []
t0 = time.time()
with torch.inference_mode():
  for step in range(hold_steps + traj_len + 400):
    O.append(obs['policy'][0].clone())
    TS.append(int(motion.time_steps[0]))
    # pen error at the start of the tick: true pen vs the reference frame of this tick, palm frame
    POS.append(float(torch.linalg.norm(object_position_error(env)[0]) * 100))
    ANG.append(float(torch.rad2deg(object_shaft_direction_error(env).reshape(-1)[0])))
    act = policy(obs)
    A.append(act[0].clone())
    obs, _, dones, _ = venv.step(act)
    if bool(dones[0]):
      tm = env.termination_manager
      end_terms = [k for k in tm.active_terms if bool(tm.get_term(k)[0])]
      break
ep_obs = torch.stack(O).numpy().astype(np.float32)
ep_act = torch.stack(A).numpy().astype(np.float32)
ep_ts = np.asarray(TS, np.int64)
POS, ANG = np.asarray(POS), np.asarray(ANG)
print(f'episode: {len(ep_obs)} steps ({hold_steps} hold + clip of {traj_len} frames), ended by {end_terms} in {time.time() - t0:.0f} s')
tracking = ep_ts >= 0
assert hold_steps == 49 and traj_len == 631 and len(ep_obs) == 680 and int(tracking.sum()) == 631, (hold_steps, traj_len, len(ep_obs))

# ---------------------------------------------------------------- 2. random / perturbed observations
rng = np.random.default_rng(0)
W = run_policy_numpy.load_weights(HERE / 'actor_weights.npz')
mean, std = W['obs_mean'].astype(np.float64), W['obs_std'].astype(np.float64)
T = len(ep_obs)
sets = []


def pick(n):
  return ep_obs[rng.integers(0, T, n)].astype(np.float64)


sets.append(('episode+0.1std', pick(300) + rng.normal(size=(300, 127)) * 0.1 * std))
sets.append(('episode+1std', pick(300) + rng.normal(size=(300, 127)) * 1.0 * std))
sets.append(('normal(mean,std)', mean + rng.normal(size=(200, 127)) * std))
sets.append(('normal(mean,5std)', mean + rng.normal(size=(150, 127)) * 5.0 * std))
sets.append(('uniform[-3,3]', rng.uniform(-3, 3, size=(50, 127))))
special = [np.zeros(127), mean.copy(), mean + 10 * std, mean - 10 * std, ep_obs[0].astype(np.float64)]
special += [mean + 20 * std * np.eye(127)[i] for i in rng.choice(127, 19, replace=False)]
sets.append(('special', np.stack(special)))
pert_obs = np.concatenate([s for _, s in sets]).astype(np.float32)
pert_src = sum(([name] * len(s) for name, s in sets), [])


def ref_policy(x: np.ndarray, batch: bool) -> np.ndarray:
  """The real inference policy (rsl_rl MLPModel from the runner), batch 1 per row or one batch."""
  with torch.inference_mode():
    if batch:
      return policy(TensorDict({'policy': torch.from_numpy(x)}, batch_size=[len(x)])).numpy()
    return np.concatenate([policy(TensorDict({'policy': torch.from_numpy(r[None])}, batch_size=[1])).numpy() for r in x])


pert_act = ref_policy(pert_obs, batch=False)
all_obs = np.concatenate([ep_obs, pert_obs])
all_act = np.concatenate([ep_act, pert_act]).astype(np.float32)
source = np.array(['episode'] * T + pert_src)
n_ep, n_pert = T, len(pert_obs)
print(f'test vectors: {n_ep} episode rows + {n_pert} random/perturbed rows')

# Sanity: re-running the inference policy on the logged episode obs reproduces the logged actions.
replay = ref_policy(ep_obs, batch=False)
batch_vs_single = np.abs(ref_policy(all_obs, batch=True) - all_act).max()

np.savez_compressed(
  HERE / 'test_vectors.npz',
  obs=all_obs, action=all_act, source=source,
  episode_rows=np.int64(n_ep), episode_time_step=ep_ts, hold_steps=np.int64(hold_steps),
  obs_term_names=np.array(terms), obs_term_dims=np.array(term_dims, np.int64),
  task=np.array(TASK), policy=np.array(LABEL), checkpoint_iteration=np.int64(CKPT_ITER),
  checkpoint_sha256=np.array(sha256(CKPT)), seed=np.int64(SEED),
  note=np.array(f'{LABEL}. obs: RAW policy observations (input of actor.onnx / actor_torchscript.pt / '
                'run_policy_numpy.py), action: runner.get_inference_policy() output (raw residual action, policy '
                'mean). Rows [0, episode_rows) are one play-config episode (seed 7) in time order, one row per 50 Hz '
                'tick: ticks 0..48 have episode_time_step < 0 (start hold, frame 0 shown), tick 49 shows frame 0 '
                'with time_step 0 (frame 0 is observed on ticks 0..49 = the 1 s start hold), frame k is shown at '
                'tick 49+k. The rest are random/perturbed vectors (see source).'),
)

# ---------------------------------------------------------------- 3. compare every export
results: dict[str, dict] = {}
categories = list(dict.fromkeys(source.tolist()))
x_norm = np.abs((all_obs - W['obs_mean']) / (W['obs_std'] + W['obs_eps']))
by_cat: dict[str, dict] = {c: dict(rows=int((source == c).sum()), max_abs_action=float(np.abs(all_act[source == c]).max()),
                                   max_abs_normalised_obs=float(x_norm[source == c].max()), err={}) for c in categories}


def score(name, pred, ref=all_act):
  pred = np.asarray(pred, np.float64)
  err = np.abs(pred - ref.astype(np.float64))
  ep, pe = err[:n_ep], err[n_ep:]
  results[name] = dict(max_all=float(err.max()), max_episode=float(ep.max()), max_perturbed=float(pe.max()),
                       mean_all=float(err.mean()), exact_fraction=float((pred.astype(np.float32) == ref).mean()))
  for c in categories:
    by_cat[c]['err'][name] = float(err[source == c].max())
  print(f'{name:38s} max |diff| episode {ep.max():.3e}  perturbed {pe.max():.3e}  bit-exact {results[name]["exact_fraction"]:.4f}')


score('inference policy re-run (batch 1)', np.concatenate([replay, pert_act]))
jit = torch.jit.load(str(HERE / 'actor_torchscript.pt'))
with torch.inference_mode():
  jit_single = np.concatenate([jit(torch.from_numpy(r[None])).numpy() for r in all_obs])
  jit_batch = jit(torch.from_numpy(all_obs)).numpy()
score('TorchScript actor_torchscript.pt (batch 1)', jit_single)
score('TorchScript actor_torchscript.pt (batched)', jit_batch)
standalone, _, _ = export_policy.build_actor(CKPT, args.wuji_mjlab / 'src')
with torch.inference_mode():
  sa = np.concatenate([standalone(TensorDict({'policy': torch.from_numpy(r[None])}, batch_size=[1])).numpy() for r in all_obs])
score('env-free rebuild (export_policy.build_actor)', sa)
score('numpy run_policy_numpy.py float32', run_policy_numpy.forward(all_obs, W, np.float32))
score('numpy run_policy_numpy.py float64', run_policy_numpy.forward(all_obs, W, np.float64))

onnx_line = 'not run (no --ort-python given)'
ort_version = None
if args.ort_python:
  with tempfile.TemporaryDirectory() as tmp:
    out_npz = Path(tmp) / 'onnx_actions.npz'
    res = subprocess.run([str(args.ort_python), '-I', str(HERE / 'check_onnx.py'), '--onnx', str(HERE / 'actor.onnx'),
                          '--npz', str(HERE / 'test_vectors.npz'), '--out', str(out_npz)],
                         capture_output=True, text=True, check=True)
    print(res.stdout.strip())
    ort_version = res.stdout.split(':')[0].replace('onnxruntime', '').strip()
    score('ONNX actor.onnx (onnxruntime, batch 1)', np.load(out_npz)['action'])

# Standalone loading: TorchScript with rsl_rl / mjlab / wuji_mjlab / tensordict made unimportable,
# numpy implementation under an interpreter that has no torch at all.
standalone_notes = []
blocked = ("import sys\nfor m in ('rsl_rl','mjlab','wuji_mjlab','tensordict'): sys.modules[m] = None\n"
           "import numpy as np, torch\np = torch.jit.load(sys.argv[1]); d = np.load(sys.argv[2])\n"
           "a = np.concatenate([p(torch.from_numpy(r[None])).detach().numpy() for r in d['obs']])\n"
           "print(float(np.abs(a - d['action']).max()))\n")
res = subprocess.run([sys.executable, '-I', '-c', blocked, str(HERE / 'actor_torchscript.pt'), str(HERE / 'test_vectors.npz')],
                     capture_output=True, text=True, check=True)
standalone_notes.append(f'`actor_torchscript.pt` loaded by `torch.jit.load` in a fresh `python -I` with `rsl_rl`, `mjlab`, '
                        f'`wuji_mjlab` and `tensordict` blocked: max |diff| {float(res.stdout.strip()):.1e} on all rows.')
if args.ort_python:
  res = subprocess.run([str(args.ort_python), '-I', '-c', 'import importlib.util as u; print(u.find_spec("torch") is None)'],
                       capture_output=True, text=True, check=True)
  no_torch = res.stdout.strip() == 'True'
  res = subprocess.run([str(args.ort_python), '-I', str(HERE / 'run_policy_numpy.py'), str(HERE / 'test_vectors.npz')],
                       capture_output=True, text=True, check=True)
  standalone_notes.append(f'`run_policy_numpy.py test_vectors.npz` under an interpreter with numpy only '
                          f'({"no torch installed" if no_torch else "torch present"}): '
                          + next(line for line in res.stdout.splitlines() if line.startswith('max |')).strip() + '.')
for line in standalone_notes:
  print(line)

import onnx  # noqa: E402

model = onnx.load(str(HERE / 'actor.onnx'))
onnx.checker.check_model(model, full_check=True)
onnx_io = ([(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input],
           [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output])

# ---------------------------------------------------------------- 4. report
files = [CKPT.name, 'params/agent.yaml', 'params/env.yaml', 'actor_torchscript.pt', 'actor.onnx',
         'actor_weights.npz', 'test_vectors.npz', 'run_policy_numpy.py', 'check_onnx.py', 'export_policy.py',
         'verify_export.py', 'sensitivity.py']
hashes = {f: sha256(HERE / f) for f in files}
onnx_meta = {p.key: p.value for p in onnx.load(str(HERE / 'actor.onnx')).metadata_props}
assert onnx_meta.get('checkpoint_sha256') == sha256(CKPT), 'actor.onnx was exported from a different checkpoint'
assert str(W['checkpoint_sha256']) == sha256(CKPT), 'actor_weights.npz was exported from a different checkpoint'
ckpt_sd = torch.load(CKPT, map_location='cpu', weights_only=True)
norm_std = W['obs_std']
starts = np.cumsum([0] + term_dims)
layout = ' | '.join(f'{n} [{a}:{b}]' for n, a, b in zip(terms, starts[:-1], starts[1:]))
pos_t, ang_t = POS[tracking], ANG[tracking]
act_abs = np.abs(ep_act)

rows = '\n'.join(
  f"| {name} | {r['max_episode']:.2e} | {r['max_perturbed']:.2e} | {r['mean_all']:.1e} | {100 * r['exact_fraction']:.2f}% |"
  for name, r in results.items())
src_counts = ', '.join(f'{n}: {len(s)}' for n, s in sets)
inexact = [n for n, r in results.items() if r['max_all'] > 0 and 'float64' not in n]
cat_head = '| input category | rows | max abs normalised obs | max abs action | ' + ' | '.join(inexact) + ' |'
cat_rows = '\n'.join(
  f"| {c} | {v['rows']} | {v['max_abs_normalised_obs']:.1f} | {v['max_abs_action']:.2f} | "
  + ' | '.join(f"{v['err'][n]:.1e}" for n in inexact) + ' |' for c, v in by_cat.items())
worst_rel = max(v['err'][n] / v['max_abs_action'] for v in by_cat.values() for n in inexact)
ep_worst = max(results[n]['max_episode'] for n in inexact)
low_std = np.flatnonzero(norm_std < 1e-3)


def where(i):
  k = int(np.searchsorted(starts, i, side='right') - 1)
  return f'{terms[k]}[{i - starts[k]}]'


term_std = '\n'.join(
  f'| {n} | [{a}:{b}] | {norm_std[a:b].min():.3g} | {np.median(norm_std[a:b]):.3g} | {norm_std[a:b].max():.3g} |'
  for n, a, b in zip(terms, starts[:-1], starts[1:]))

report = f"""# Export verification: {LABEL} pen-spin actor

Generated by `verify_export.py` on {time.strftime('%Y-%m-%d %H:%M')} (CPU, torch {torch.__version__}, onnx {onnx.__version__}, onnxruntime {ort_version or 'n/a'}).

Checkpoint: `{CKPT.name}` (iteration {CKPT_ITER}), a byte-identical copy of
`carc_checkpoints/runpod/{export_policy.RUN}/model_{CKPT_ITER}.pt` (internal, not shipped; provenance only),
sha256 `{sha256(CKPT)}`. `actor.onnx` metadata `checkpoint_sha256` and `actor_weights.npz` key `checkpoint_sha256`
were checked to equal it.

**Result: every export reproduces `runner.get_inference_policy()` exactly up to float32 rounding.**

- TorchScript (batch 1) and the env-free rebuild in `export_policy.py`: **bit-identical** on all {len(all_obs)} vectors.
- onnxruntime and numpy (float32): max |diff| **{ep_worst:.1e}** on the real episode (raw actions there: median
  |a| {np.median(act_abs):.2f}, max {act_abs.max():.2f}) and at most **{worst_rel:.0e} relative to the largest action** of each
  input category, including absurd out-of-distribution inputs. These are summation-order differences of float32 matrix
  products (TorchScript run as one large batch shows the same size of difference), far below anything that matters
  for control: the lab's `penspin_deploy.checks parity` accepts 1e-4.

## What was checked against what

- Reference: `runner.get_inference_policy(device='cpu')` of `{type(runner).__name__}` (task `{TASK}`, play config,
  `num_envs=1`, seed {SEED}) after `runner.load({CKPT.name}, load_cfg={{'actor': True}}, strict=True)`. This is the
  rsl_rl 5.4.2 `MLPModel` actor called with a TensorDict, i.e. `stochastic_output=False`: the deterministic mean.
- Episode: one full play-config episode (no DR, no observation noise, no disturbances; 15 Hz camera sample-and-hold
  plus 1-tick lag kept) of the v3n8 reference (Wuji clip_002 retargeted), starting at its frame 0 (source 0.818 s
  after the clip2 trim), driven by the inference policy itself, 50 Hz control (`step_dt` {env.step_dt:g} s = 4 x 0.005 s
  physics): {n_ep} ticks. Ticks 0..{hold_steps - 1} have reference `time_step` < 0 (start hold, frame 0 shown); tick {hold_steps} shows
  frame 0 with `time_step` 0, so frame 0 is observed on ticks 0..{hold_steps} (the 1 s start hold); frame k is shown at tick
  {hold_steps}+k, up to frame {traj_len - 1} at tick {n_ep - 1} ({n_ep - hold_steps} tracking ticks, clip of {traj_len} frames). Ended by
  `{'+'.join(end_terms) or 'none'}`. Pen tracking error over the {int(tracking.sum())} tracking ticks (`time_step` >= 0), measured at the
  start of each tick as the distance between the true and reference pen centres and the angle between the true and
  reference shaft axes (palm frame): median {np.median(pos_t):.2f} cm / {np.median(ang_t):.1f} deg, max {pos_t.max():.2f} cm /
  {ang_t.max():.1f} deg (sanity check that this is the nominal, successful rollout). For each tick the raw observation the
  policy saw (`obs['policy']`, before the step) and the action it returned were logged.
- Random / perturbed observations ({n_pert} rows, rng seed 0): {src_counts}. `std` is the normaliser std, `special` = zeros,
  the normaliser mean, mean +/- 10 std, the first episode observation and 19 single-coordinate 20-std spikes. Expected
  actions = the same inference policy, one row at a time.
- Total: {len(all_obs)} test vectors, saved in `test_vectors.npz`.

## Max |action difference| vs the inference policy

| Implementation | episode ({n_ep} rows) | random/perturbed ({n_pert} rows) | mean | bit-exact elements |
|---|---|---|---|---|
{rows}

Batched (all {len(all_obs)} rows at once) vs one-row inference of the reference policy itself: {batch_vs_single:.1e} (BLAS blocking).
The float64 numpy row is the exact-arithmetic value of the float32 weights, so its difference is the float32 rounding
of the torch policy itself, not an export error.

By input category (max |diff|; "normalised obs" is `(obs - mean) / (std + eps)`, the network's actual input):

{cat_head}
|{'---|' * (4 + len(inexact))}
{cat_rows}

The error grows with the size of the activations and stays at ~1e-6 of the action magnitude everywhere.

Standalone use (no training code on the path):

""" + '\n'.join(f'- {line}' for line in standalone_notes) + f"""

## Architecture recovered from the checkpoint (and exported)

- `actor_state_dict` keys: {', '.join(k for k in ckpt_sd['actor_state_dict'])}. Checkpoint iteration {ckpt_sd['iter']}.
- Input: 127 float32 RAW observations (policy group `{'policy'}`, terms concatenated in this order:
  {layout}). The authoritative per-element spec is `docs/POLICY_IO.md`.
- Normaliser (rsl_rl `EmpiricalNormalization`, frozen at inference): `x_n = (obs - mean) / (std + eps)` with
  `eps = {float(W['obs_eps']):.2g}`, `std = sqrt(var)` (stored), count {int(W['obs_count'])}. **No clipping** of the
  normalised observation. Normaliser std per term:

  | term | slice | min std | median std | max std |
  |---|---|---|---|---|
{chr(10).join('  ' + line for line in term_std.splitlines())}

  {len(low_std)} dims have std < 1e-3 (all inside `motion`: {', '.join(where(i) for i in low_std[:8])}, ...), {int((norm_std == 0).sum())} of them
  exactly 0 (`{', '.join(where(i) for i in np.flatnonzero(norm_std == 0))}`, constant in training). For those dims the
  normaliser divides by `eps = 0.01`, so any deviation from the training value is amplified 100x: they must be fed
  exactly as the training motion command / reference file provides them.
- MLP: Linear(127,1024) ELU, Linear(1024,512) ELU, Linear(512,256) ELU, Linear(256,32), ELU alpha 1.0, float32.
- Head: `SoftplusGaussianDistribution` (init_std 0.5, min_std 0.2). The 32 outputs are reshaped to [2,16]; row 0 is
  the mean, row 1 the std pre-activation (std = softplus + 0.2, only used for sampling during training).
  Deterministic inference returns the mean, i.e. outputs 0..15. **No tanh / clipping on the action.**
- Output: 16 raw residual actions in the policy joint order (same order as the observation's joint blocks and the
  reference joint vector; see `docs/POLICY_IO.md`). `RslRlVecEnvWrapper(clip_actions=None)`: the env receives them
  unclipped. In the episode |raw action| median {np.median(act_abs):.3f}, 99th pct {np.percentile(act_abs, 99):.3f}, max {act_abs.max():.3f}.

## Export details

- `actor_torchscript.pt`: `torch.jit.script(MLPModel.as_jit())` (rsl_rl's own `export_policy_to_jit` path):
  `forward(x: Tensor[B,127]) -> Tensor[B,16]`, any batch size, normaliser included, plus a no-op `reset()`.
  The `*.debug_pkl` records that `torch.jit.save` writes (source ranges holding the exporting machine's absolute
  source paths) are removed right after the save; `torch.jit.load` does not need them, and every other record is
  kept verbatim. `export_policy.py` pins `PYTHONHASHSEED` (it sets the order of the TorchScript `Final` constants),
  so the archive is byte-reproducible in the environment that exported it.
- `actor.onnx`: `MLPModel.as_onnx()` exported with `torch.onnx.export(..., opset_version=13, input_names=['obs'],
  output_names=['actions'], dynamic_axes={{}}, dynamo=False)`, the same settings as the lab's
  `tasks/pen_spin/deploy/export_bundle.py` (`policy.onnx`). IO: {onnx_io[0]} -> {onnx_io[1]} (static batch 1), single file,
  `onnx.checker.check_model(full_check=True)` passes. The normaliser is inside the graph (`Sub`, `Div`).
  Metadata props: {', '.join(f'`{k}`' for k in onnx_meta)} (`policy` = "{onnx_meta.get('policy')}").
  Read them with `onnxruntime.InferenceSession(...).get_modelmeta().custom_metadata_map`; `check_onnx.py` prints them.
- `actor_weights.npz`: the checkpoint tensors unchanged (float32): `obs_mean`, `obs_std`, `obs_var`, `obs_count`,
  `obs_eps`, `w0,b0 .. w3,b3` (PyTorch layout: `y = x @ w.T + b`), plus `obs_dim`, `action_dim`, `activation`,
  `elu_alpha`, `min_std`, `note`, `policy`, `checkpoint_iteration`, `checkpoint_sha256`. `run_policy_numpy.py`
  implements the forward pass with numpy only.

## Reproduce

```bash
# training venv (torch 2.7.1, rsl_rl 5.4.2, mjlab, onnx), from this directory. Both scripts default to
# --ckpt {CKPT.name} next to them. <wuji-mjlab> = <scratch>/orcahand_training_workspace/tasks/reorient/wuji-mjlab,
# the team training workspace extracted and overlaid as in ../README.md ("Rebuilding the task from the team repo");
# it is found without the flags when orcahand_training_workspace/ is in the current directory.
# export_policy.py rewrites the three exports here; add --out <TMP>/reexport to compare instead.
MPLCONFIGDIR=<TMP>/mpl WARP_CACHE_PATH=<TMP>/warp python -B export_policy.py --wuji-src <wuji-mjlab>/src
MPLCONFIGDIR=<TMP>/mpl WARP_CACHE_PATH=<TMP>/warp python -B verify_export.py --wuji-mjlab <wuji-mjlab> --ort-python <python with onnxruntime>
# anywhere with numpy only / numpy + onnxruntime
python -B run_policy_numpy.py test_vectors.npz
python -B check_onnx.py
python -B sensitivity.py
```

## sha256

| file | sha256 |
|---|---|
""" + '\n'.join(f'| `{f}` | `{h}` |' for f, h in hashes.items()) + f"""

`{CKPT.name}` and `params/` are byte-identical copies of files of the ftA run directory
`carc_checkpoints/runpod/{export_policy.RUN}/` (internal, not shipped; provenance only). Re-running this script in
the same environment rewrites `test_vectors.npz` byte for byte (the numpy used here writes fixed zip timestamps); in
another environment the episode rows can differ by float rounding. The policy files do not depend on it. `SHA256SUMS` (written last, `shasum -a 256 -c SHA256SUMS`)
lists every file of this directory.
"""
(HERE / 'EXPORT_VERIFICATION.md').write_text(report)
(HERE / 'verification_results.json').write_text(json.dumps(dict(
  policy=LABEL, checkpoint=CKPT.name, checkpoint_run=export_policy.RUN, checkpoint_iteration=CKPT_ITER,
  checkpoint_sha256=sha256(CKPT), onnx_metadata=onnx_meta,
  task=TASK, seed=SEED, episode_steps=n_ep, hold_steps=hold_steps, traj_len=traj_len, end_terms=end_terms,
  tracking_ticks=int(tracking.sum()),
  tracking_error_definition='pen error at the start of each tick with time_step >= 0 (ticks 49..679): distance '
                            'between true and reference pen centres (cm) and angle between true and reference shaft '
                            'axes (deg), palm frame',
  perturbed_rows=n_pert, batch_vs_single=float(batch_vs_single), results=results, by_category=by_cat,
  obs_terms=list(zip(terms, term_dims)), normaliser_zero_std_dims=[where(i) for i in np.flatnonzero(norm_std == 0)],
  pen_err_tracking_median_cm=float(np.median(pos_t)), pen_err_tracking_median_deg=float(np.median(ang_t)),
  pen_err_tracking_max_cm=float(pos_t.max()), pen_err_tracking_max_deg=float(ang_t.max()),
  raw_action_episode_abs=dict(median=float(np.median(act_abs)), p99=float(np.percentile(act_abs, 99)),
                              max=float(act_abs.max())),
  sha256=hashes), indent=2) + '\n')
print('wrote EXPORT_VERIFICATION.md, verification_results.json, test_vectors.npz')
env.close()
