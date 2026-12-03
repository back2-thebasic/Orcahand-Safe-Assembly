"""Run actor.onnx with onnxruntime on a .npz of RAW observations (needs only numpy + onnxruntime).

    python check_onnx.py [--onnx actor.onnx] [--npz test_vectors.npz] [--key obs] [--expect-key action]
                         [--out onnx_actions.npz]

The model has a static batch of 1 (input "obs" [1,127], output "actions" [1,16]), like the lab's deploy
policy.onnx, so rows are run one at a time. With --expect-key (default "action") present in the .npz,
prints the max |difference| against it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--onnx', type=Path, default=HERE / 'actor.onnx')
  ap.add_argument('--npz', type=Path, default=HERE / 'test_vectors.npz')
  ap.add_argument('--key', default='obs')
  ap.add_argument('--expect-key', default='action')
  ap.add_argument('--out', type=Path)
  args = ap.parse_args()

  options = ort.SessionOptions()
  options.intra_op_num_threads = 1  # as penspin_deploy.bundle.OnnxPolicy
  options.inter_op_num_threads = 1
  sess = ort.InferenceSession(str(args.onnx), sess_options=options, providers=['CPUExecutionProvider'])
  (inp,), (out,) = sess.get_inputs(), sess.get_outputs()
  print(f'onnxruntime {ort.__version__}: {inp.name} {inp.shape} {inp.type} -> {out.name} {out.shape} {out.type}')
  meta = sess.get_modelmeta().custom_metadata_map
  if 'policy' in meta:
    print(f"{meta['policy']} (checkpoint sha256 {meta.get('checkpoint_sha256')})")
  with np.load(args.npz, allow_pickle=False) as data:
    obs = np.atleast_2d(data[args.key]).astype(np.float32)
    expected = data[args.expect_key] if args.expect_key in data.files else None
    episode_rows = int(data['episode_rows']) if 'episode_rows' in data.files else None
    npz_sha = str(data['checkpoint_sha256']) if 'checkpoint_sha256' in data.files else None
  if npz_sha and meta.get('checkpoint_sha256') and npz_sha != meta['checkpoint_sha256']:
    print(f'WARNING: {args.npz.name} was made with checkpoint {npz_sha}, the ONNX model with {meta["checkpoint_sha256"]}')
  action = np.concatenate([sess.run([out.name], {inp.name: row[None]})[0] for row in obs])
  print(f'obs {obs.shape} -> action {action.shape}')
  if expected is not None:
    err = np.abs(action.astype(np.float64) - np.atleast_2d(expected).astype(np.float64))
    print(f'max |onnx - {args.expect_key}| = {err.max():.3e}  (mean {err.mean():.3e}, worst row {int(err.max(-1).argmax())})')
    if episode_rows:
      print(f'  episode rows [0, {episode_rows}): {err[:episode_rows].max():.3e}   '
            f'random/perturbed rows: {err[episode_rows:].max():.3e}')
  if args.out:
    np.savez(args.out, action=action)
    print('wrote', args.out)


if __name__ == '__main__':
  main()
