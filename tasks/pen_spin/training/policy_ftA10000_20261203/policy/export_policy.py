"""Export the ftA 10000 actor (rsl_rl 5.4.2 MLPModel) to TorchScript, ONNX and a numpy weight file.

Builds the exact rsl_rl class the runner uses for inference (MLPModel with EmpiricalNormalization and the
SoftplusGaussianDistribution head), loads the checkpoint's actor_state_dict with strict=True, and writes:

  actor_torchscript.pt  torch.jit.script(MLPModel.as_jit()): forward(obs_raw[B,127]) -> action[B,16],
                        without the *.debug_pkl records (stripped right after torch.jit.save, see below)
  actor.onnx            same graph, opset 13, input "obs" [1,127] float32, output "actions" [1,16] float32
                        (the I/O names, opset and static batch of the lab's deploy/export_bundle.py policy.onnx)
  actor_weights.npz     normaliser statistics and all four Linear layers as float32, for run_policy_numpy.py

actor.onnx and actor_weights.npz carry the checkpoint's iteration and sha256 (ONNX metadata props / npz keys), so a
deployed file can always be traced back to the checkpoint it came from.

No environment is needed. Run with the training venv (torch 2.7.1, rsl_rl 5.4.2, onnx), with -B so that no
__pycache__ is written into the package:

  python -B export_policy.py [--ckpt model_10000.pt] [--wuji-src <wuji-mjlab>/src] [--out <dir>]

--ckpt     defaults to model_10000.pt next to this script.
--out      defaults to this directory, i.e. the published files are overwritten; use e.g. --out <TMP>/reexport and
           compare sha256 to check a re-export.
--wuji-src is only used to import SoftplusGaussianDistribution (the class named in params/agent.yaml). Default: the
           first existing of orcahand_training_workspace/tasks/reorient/wuji-mjlab/src under the current directory
           (the team training workspace, extracted and overlaid as in ../README.md, "Rebuilding the task from the
           team repo") and under the directory two levels above this package folder. Nothing is needed if
           wuji_mjlab is already importable (installed in the venv). Its deterministic output is the first slice of
           the MLP output, exactly like rsl_rl's HeteroscedasticGaussianDistribution, which is used as a fallback
           when wuji_mjlab cannot be imported: actor.onnx and actor_weights.npz are then byte-identical and the
           TorchScript computes the same function, but its archive differs (other TorchScript class-mangle numbers).

Debug records and reproducibility:
  torch.jit.save writes a <module>.py.debug_pkl record next to every code record. These hold source ranges, i.e. the
  absolute paths of the exporting machine's rsl_rl / torch source files, and torch.jit.load does not need them, so
  strip_torchscript_debug() removes them right after the save. Every other record is kept verbatim (same order,
  same compression, same compressed bytes, PyTorch's 64-byte data alignment); only the zip offsets change.
  torch.jit.script writes each module's Final constants (Linear in/out_features, ELU alpha/inplace, Unflatten
  dim/unflattened_size) in Python set order, which depends on the string-hash seed, so this script re-executes itself
  with PYTHONHASHSEED=28, the seed that reproduces the published archive (actor.onnx and actor_weights.npz do not
  depend on it). With the same torch version and wuji_mjlab importable, a re-export reproduces all three files byte
  for byte in the environment that made them. Elsewhere only the 40-byte .data/serialization_id record of
  actor_torchscript.pt can differ: PyTorch derives it from the platform's std::hash of the record names and a CRC
  of all records, including the debug records before they are stripped.
"""
from __future__ import annotations

import os
import sys

TORCHSCRIPT_HASH_SEED = '28'  # see the docstring: fixes the order of the Final constants in the TorchScript code
if __name__ == '__main__':
  if sys.flags.ignore_environment:
    print('warning: python -E / -I ignores PYTHONHASHSEED, so actor_torchscript.pt may differ from the published file '
          'in the order of its Final constants (same outputs)')
  elif os.environ.get('PYTHONHASHSEED') != TORCHSCRIPT_HASH_SEED:
    os.environ['PYTHONHASHSEED'] = TORCHSCRIPT_HASH_SEED
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import struct  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

HERE = Path(__file__).resolve().parent
WORKSPACE_WUJI_MJLAB = 'orcahand_training_workspace/tasks/reorient/wuji-mjlab'
OBS_DIM, ACTION_DIM = 127, 16
HIDDEN = (1024, 512, 256)
SOFTPLUS = 'wuji_mjlab.tasks.pen_spin.config.wuji_hand2.rsl_rl.distribution:SoftplusGaussianDistribution'
# Training run of the published checkpoint: carc_checkpoints/runpod/<RUN>/ (internal, not shipped; provenance only).
# model_10000.pt and params/ in this folder are byte-identical copies of its files.
RUN = '2026-12-03_10-32-53_ftA'
TASK = 'OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR'


def find_wuji_mjlab() -> Path | None:
  """The wuji-mjlab checkout of the team training workspace: under the current directory, else two levels above
  this package folder (see the module docstring). None if neither exists."""
  for base in (Path.cwd(), HERE.parents[2]):
    if (base / WORKSPACE_WUJI_MJLAB).is_dir():
      return base / WORKSPACE_WUJI_MJLAB
  return None


def strip_torchscript_debug(path: Path) -> list[str]:
  """Rewrite a torch.jit.save archive in place without its *.debug_pkl records and return their names.

  Works on the zip layout PyTorch writes (stored or deflated records, each followed by a data descriptor, data
  aligned to 64 bytes by an 'FB' padding extra field, zip64 end records): the kept records' local headers, data
  and descriptors and their central directory entries are copied verbatim, in the same order; only the offsets and
  the alignment padding are recomputed. Deterministic: the same input always gives the same output.
  """
  path = Path(path)
  raw = path.read_bytes()
  with zipfile.ZipFile(io.BytesIO(raw)) as zf:
    infos, cd_pos = zf.infolist(), zf.start_dir
  assert len(raw) < 0xFFFFFFFF, 'archives of 4 GiB or more (zip64 offsets) are not supported'
  central = []
  for _ in infos:
    assert raw[cd_pos:cd_pos + 4] == b'PK\x01\x02', 'unexpected central directory layout'
    nlen, xlen, clen = struct.unpack('<HHH', raw[cd_pos + 28:cd_pos + 34])
    central.append(bytearray(raw[cd_pos:cd_pos + 46 + nlen + xlen + clen]))
    cd_pos += 46 + nlen + xlen + clen
  out, cd, kept, dropped = bytearray(), bytearray(), [], []
  for info, entry in zip(infos, central):
    if info.filename.endswith('.debug_pkl'):
      dropped.append(info.filename)
      continue
    off = info.header_offset
    head = bytearray(raw[off:off + 30])
    assert head[:4] == b'PK\x03\x04', f'unexpected local header for {info.filename}'
    flag, = struct.unpack('<H', head[6:8])
    nlen, xlen = struct.unpack('<HH', head[26:30])
    start = off + 30 + nlen + xlen
    end = start + info.compress_size
    if flag & 0x08:  # data descriptor follows the data (16 bytes with its optional signature, else 12)
      end += 16 if raw[end:end + 4] == b'PK\x07\x08' else 12
    new_off = len(out)
    pad = -(new_off + 30 + nlen + 4) % 64  # as PyTorchStreamWriter: data starts on a 64-byte boundary
    head[28:30] = struct.pack('<H', 4 + pad)
    out += head + raw[off + 30:off + 30 + nlen] + b'FB' + struct.pack('<H', pad) + b'Z' * pad + raw[start:end]
    entry[42:46] = struct.pack('<I', new_off)
    cd += entry
    kept.append(info.filename)
  n, cd_start = len(kept), len(out)
  out += cd
  eocd = len(raw) - 22
  assert raw[eocd:eocd + 4] == b'PK\x05\x06', 'archive comments are not supported'
  loc = eocd - 20
  if raw[loc:loc + 4] == b'PK\x06\x07':  # zip64 end record + locator, as PyTorch writes them
    z64, = struct.unpack('<Q', raw[loc + 8:loc + 16])
    rec = bytearray(raw[z64:z64 + 56])
    assert rec[:4] == b'PK\x06\x06' and struct.unpack('<Q', rec[4:12])[0] == 44, 'unexpected zip64 end record'
    rec[24:56] = struct.pack('<QQQQ', n, n, len(cd), cd_start)
    locator = bytearray(raw[loc:loc + 20])
    locator[8:16] = struct.pack('<Q', len(out))
    out += rec + locator
  end_rec = bytearray(raw[eocd:eocd + 22])
  end_rec[8:20] = struct.pack('<HHII', n, n, len(cd), cd_start)
  out += end_rec
  with zipfile.ZipFile(io.BytesIO(bytes(out))) as zf:
    assert zf.namelist() == kept and zf.testzip() is None
  tmp = path.with_name(path.name + '.tmp')
  tmp.write_bytes(bytes(out))
  os.replace(tmp, path)
  return dropped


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
  ap.add_argument('--wuji-src', type=Path, default=None,
                  help=f'wuji-mjlab/src (default: {WORKSPACE_WUJI_MJLAB}/src under the current directory, else two '
                       'levels above this package folder)')
  ap.add_argument('--out', type=Path, default=HERE)
  args = ap.parse_args()
  if args.wuji_src is None and find_wuji_mjlab() is not None:
    args.wuji_src = find_wuji_mjlab() / 'src'
  out = args.out.resolve()
  out.mkdir(parents=True, exist_ok=True)

  model, state, dist_class = build_actor(args.ckpt, args.wuji_src)
  norm = model.obs_normalizer
  print(model)
  print('normaliser eps', norm.eps, 'count', int(norm.count), 'until', norm.until)
  assert torch.equal(norm._std, torch.sqrt(norm._var)), 'stored _std is not sqrt(_var)'

  # (a) TorchScript: rsl_rl's own JIT export path (OnPolicyRunner.export_policy_to_jit), normaliser included.
  # The *.debug_pkl records (source paths of this machine) are removed right after the save.
  jit = torch.jit.script(model.as_jit().to('cpu').eval())
  jit.save(str(out / 'actor_torchscript.pt'))
  dropped = strip_torchscript_debug(out / 'actor_torchscript.pt')
  print(f'actor_torchscript.pt: removed {len(dropped)} *.debug_pkl records')
  reloaded = torch.jit.load(str(out / 'actor_torchscript.pt'))
  probe = torch.randn(64, OBS_DIM, generator=torch.Generator().manual_seed(0)) * 3.0
  with torch.inference_mode():
    assert torch.equal(reloaded(probe), jit(probe)), 'stripped TorchScript archive gives different outputs'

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
    # the training path (internal, not shipped; provenance only); the published copy is model_10000.pt here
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
    'PYTHONHASHSEED': None if sys.flags.ignore_environment else os.environ.get('PYTHONHASHSEED'),
    'torchscript_debug_records_removed': len(dropped),
    'files': {name: sha256(out / name) for name in ('actor_torchscript.pt', 'actor.onnx', 'actor_weights.npz')},
  }
  print(json.dumps(info, indent=2))


if __name__ == '__main__':
  main()
