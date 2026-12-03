"""Export the ftA 10000 actor (rsl_rl 5.4.2 MLPModel) to TorchScript, ONNX and a numpy weight file.

Builds the exact rsl_rl class the runner uses for inference (MLPModel with EmpiricalNormalization and the
SoftplusGaussianDistribution head), loads the checkpoint's actor_state_dict with strict=True, and writes:

  actor_torchscript.pt  torch.jit.script(MLPModel.as_jit()): forward(obs_raw[B,127]) -> action[B,16]
  actor.onnx            same graph, opset 13, input "obs" [1,127] float32, output "actions" [1,16] float32
                        (the I/O names, opset and static batch of the lab's deploy/export_bundle.py policy.onnx)
  actor_weights.npz     normaliser statistics and all four Linear layers as float32, for run_policy_numpy.py

actor.onnx and actor_weights.npz carry the checkpoint's iteration and sha256 (ONNX metadata props / npz keys), so a
deployed file can always be traced back to the checkpoint it came from.

No environment is needed. Run with the training venv (torch 2.7.1, rsl_rl 5.4.2, onnx):

  python export_policy.py [--ckpt model_10000.pt] [--wuji-src <wuji-mjlab>/src] [--out .]

--wuji-src is only used to import SoftplusGaussianDistribution (the class named in params/agent.yaml). Its
deterministic output is the first slice of the MLP output, exactly like rsl_rl's HeteroscedasticGaussianDistribution,
which is used as a fallback when wuji_mjlab cannot be imported (the exported graphs are identical either way).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
DEFAULT_WUJI_SRC = HERE.parents[2] / 'orcahand_training_workspace/tasks/reorient/wuji-mjlab/src'
OBS_DIM, ACTION_DIM = 127, 16
HIDDEN = (1024, 512, 256)
SOFTPLUS = 'wuji_mjlab.tasks.pen_spin.config.wuji_hand2.rsl_rl.distribution:SoftplusGaussianDistribution'
RUN = '2026-12-03_10-32-53_ftA'  # training run of the released checkpoint (carc_checkpoints/runpod/<RUN>/)
TASK = 'OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR'


def sha256(path: Path) -> str:
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_actor(ckpt: Path, wuji_src: Path | None):
  """The runner's actor: rsl_rl MLPModel, configured as params/agent.yaml, actor weights loaded strictly."""
  from rsl_rl.models import MLPModel

  dist = {'class_name': SOFTPLUS, 'init_std': 0.5, 'min_std': 0.2}
  if wuji_src is not None and Path(wuji_src).is_dir():
    sys.path.insert(0, str(wuji_src))
  try:
    __import__(SOFTPLUS.split(':')[0])
  except Exception as exc:  # noqa: BLE001
    print(f'note: cannot import SoftplusGaussianDistribution ({exc}); using rsl_rl HeteroscedasticGaussianDistribution, '
          'whose deterministic output (first slice) is identical')
    dist = {'class_name': 'rsl_rl.modules:HeteroscedasticGaussianDistribution', 'init_std': 0.5}
  obs = TensorDict({'policy': torch.zeros(1, OBS_DIM)}, batch_size=[1])
  model = MLPModel(obs, {'actor': ['policy']}, 'actor', ACTION_DIM, hidden_dims=HIDDEN, activation='elu',
                   obs_normalization=True, distribution_cfg=dict(dist))
  state = torch.load(ckpt, map_location='cpu', weights_only=True)['actor_state_dict']
  model.load_state_dict(state, strict=True)
  model.eval()
  return model, state, dist['class_name']


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--ckpt', type=Path, default=HERE / 'model_10000.pt')
  ap.add_argument('--wuji-src', type=Path, default=DEFAULT_WUJI_SRC)
  ap.add_argument('--out', type=Path, default=HERE)
  args = ap.parse_args()
  out = args.out.resolve()
  out.mkdir(parents=True, exist_ok=True)

  model, state, dist_class = build_actor(args.ckpt, args.wuji_src)
  norm = model.obs_normalizer
  print(model)
  print('normaliser eps', norm.eps, 'count', int(norm.count), 'until', norm.until)
  assert torch.equal(norm._std, torch.sqrt(norm._var)), 'stored _std is not sqrt(_var)'

  # (a) TorchScript: rsl_rl's own JIT export path (OnPolicyRunner.export_policy_to_jit), normaliser included.
  jit = torch.jit.script(model.as_jit().to('cpu').eval())
  jit.save(str(out / 'actor_torchscript.pt'))

  # (b) ONNX: rsl_rl's ONNX wrapper (normaliser + MLP + mean slice), exported like the lab's export_bundle.py.
  onnx_model = model.as_onnx(verbose=False).to('cpu').eval()
  torch.onnx.export(onnx_model, torch.zeros(1, OBS_DIM), str(out / 'actor.onnx'), export_params=True,
                    opset_version=13, input_names=['obs'], output_names=['actions'], dynamic_axes={},
                    dynamo=False)
  import onnx

  m = onnx.load(str(out / 'actor.onnx'))
  ckpt_iter = int(torch.load(args.ckpt, map_location='cpu', weights_only=True)['iter'])
  ckpt_sha = sha256(args.ckpt)
  label = f'OrcaHand v1 pen spin, run ftA ({RUN}) iteration {ckpt_iter}'
  meta = {
    'policy': f'{label} (rsl_rl 5.4.2 MLPModel actor, deterministic mean)',
    'checkpoint': f'{args.ckpt.name} = carc_checkpoints/runpod/{RUN}/model_{ckpt_iter}.pt',
    'checkpoint_iteration': str(ckpt_iter),
    'checkpoint_sha256': ckpt_sha,
    'task': TASK,
    'reference': 'v3n8 reference (Wuji clip_002 retargeted): 631 frames at 50 Hz, one frame per 50 Hz control tick',
    'input': 'obs float32 [1,127]: RAW policy observation (not normalised), order per docs/POLICY_IO.md',
    'output': 'actions float32 [1,16]: raw residual action (policy mean), before scale/clip/EMA; not joint targets',
    'post_processing': 'target = ref_qpos[frame] + EMA_0.5(clip(0.5*raw, +/-0.6)), clamped to profile '
                       'command_range_rad (not the MJCF ctrlrange); next obs last_action = raw',
    'normalizer': f'(obs - mean) / (std + {norm.eps}) inside the graph, no clipping',
  }
  for k, v in meta.items():
    m.metadata_props.append(onnx.StringStringEntryProto(key=k, value=v))
  onnx.checker.check_model(m, full_check=True)
  onnx.save(m, str(out / 'actor.onnx'))
  assert not (out / 'actor.onnx.data').exists()

  # (c) numpy weights: exactly the checkpoint tensors, float32.
  W = {
    'obs_mean': state['obs_normalizer._mean'][0].numpy(),
    'obs_std': state['obs_normalizer._std'][0].numpy(),
    'obs_var': state['obs_normalizer._var'][0].numpy(),
    'obs_count': np.int64(state['obs_normalizer.count']),
    'obs_eps': np.float32(norm.eps),
    'activation': np.array('elu'),
    'elu_alpha': np.float32(1.0),
    'obs_dim': np.int64(OBS_DIM),
    'action_dim': np.int64(ACTION_DIM),
    'min_std': np.float32(0.2),
    'note': np.array('action = (layer 3 output)[:16] (mean). Rows 16:32 of w3/b3 are the std head: '
                     'std = softplus(out[16:32]) + min_std, unused at deterministic inference.'),
    'policy': np.array(label),
    'checkpoint_iteration': np.int64(ckpt_iter),
    'checkpoint_sha256': np.array(ckpt_sha),
  }
  for i, idx in enumerate((0, 2, 4, 6)):
    W[f'w{i}'] = state[f'mlp.{idx}.weight'].numpy()
    W[f'b{i}'] = state[f'mlp.{idx}.bias'].numpy()
  np.savez(out / 'actor_weights.npz', **W)

  info = {
    'policy': label,
    'checkpoint_sha256': ckpt_sha,
    'distribution_class': dist_class,
    'torch': torch.__version__, 'onnx': onnx.__version__,
    'files': {name: sha256(out / name) for name in ('actor_torchscript.pt', 'actor.onnx', 'actor_weights.npz')},
  }
  print(json.dumps(info, indent=2))


if __name__ == '__main__':
  main()
