"""Dependency-free (numpy only) implementation of the ftA 10000 pen-spin actor.

    action = MLP((obs_raw - obs_mean) / (obs_std + obs_eps))[:16]

MLP: Linear(127,1024) ELU  Linear(1024,512) ELU  Linear(512,256) ELU  Linear(256,32); ELU alpha = 1.
The last layer's first 16 outputs are the policy mean (the deterministic action that
runner.get_inference_policy() returns); outputs 16..31 are the std head and are unused.
No observation clipping and no action clipping happen inside the policy.

Input:  RAW policy observation, float, shape (127,) or (N, 127), in the order of docs/POLICY_IO.md.
Output: raw residual action, shape (16,) or (N, 16). It is NOT a joint target; see docs/POLICY_IO.md
        for the post-processing (scale, residual clip, EMA, add to the reference joint positions).

Library use:
    from run_policy_numpy import load_weights, forward
    W = load_weights('actor_weights.npz')
    action = forward(obs, W)

CLI (runs on a .npz of observations):
    python run_policy_numpy.py OBS.npz [--key obs] [--weights actor_weights.npz] [--out actions.npz]
                                       [--expect-key action] [--float64]
    python run_policy_numpy.py test_vectors.npz        # self-test against the bundled test vectors
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_weights(path: str | Path = HERE / 'actor_weights.npz') -> dict[str, np.ndarray]:
  with np.load(path, allow_pickle=False) as data:
    return {k: data[k] for k in data.files}


def _elu(x: np.ndarray) -> np.ndarray:
  # torch.nn.ELU(alpha=1): x if x > 0 else expm1(x)
  return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def forward(obs: np.ndarray, W: dict[str, np.ndarray], dtype=np.float32) -> np.ndarray:
  """Deterministic action for RAW observations, (127,) -> (16,) or (N,127) -> (N,16).

  dtype=np.float32 reproduces the torch/ONNX float32 arithmetic up to summation-order rounding;
  dtype=np.float64 gives the exact-arithmetic value of the float32 weights.
  """
  obs = np.asarray(obs)
  single = obs.ndim == 1
  x = np.atleast_2d(obs).astype(dtype)
  if x.shape[-1] != int(W['obs_dim']):
    raise ValueError(f"expected {int(W['obs_dim'])} observation values, got {x.shape[-1]}")
  # Normaliser, same op order as rsl_rl EmpiricalNormalization: (x - mean) / (std + eps); std + eps in float32.
  denom = (W['obs_std'].astype(np.float32) + np.float32(W['obs_eps'])).astype(dtype)
  x = (x - W['obs_mean'].astype(dtype)) / denom
  for i in range(4):
    x = x @ W[f'w{i}'].astype(dtype).T + W[f'b{i}'].astype(dtype)
    if i < 3:
      x = _elu(x)
  action = x[:, : int(W['action_dim'])]
  return action[0] if single else action


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('obs_npz', type=Path, help='.npz holding an (N,127) or (127,) array of RAW observations')
  ap.add_argument('--key', default='obs', help='array name of the observations in OBS.npz (default: obs)')
  ap.add_argument('--weights', type=Path, default=HERE / 'actor_weights.npz')
  ap.add_argument('--out', type=Path, help='write the actions to this .npz (key "action")')
  ap.add_argument('--expect-key', default='action',
                  help='if OBS.npz has this array, compare against it (default: action)')
  ap.add_argument('--float64', action='store_true', help='compute in float64 instead of float32')
  args = ap.parse_args()

  W = load_weights(args.weights)
  if 'policy' in W:
    print(f"{W['policy']} (checkpoint sha256 {W['checkpoint_sha256']})")
  with np.load(args.obs_npz, allow_pickle=False) as data:
    obs = data[args.key]
    expected = data[args.expect_key] if args.expect_key in data.files else None
    episode_rows = int(data['episode_rows']) if 'episode_rows' in data.files else None
  action = forward(obs, W, np.float64 if args.float64 else np.float32)
  print(f'obs {obs.shape} -> action {action.shape}')
  if expected is not None:
    err = np.abs(np.atleast_2d(action).astype(np.float64) - np.atleast_2d(expected).astype(np.float64))
    print(f'max |numpy - {args.expect_key}| = {err.max():.3e}  (mean {err.mean():.3e}, worst row {int(err.max(-1).argmax())})')
    if episode_rows:
      print(f'  episode rows [0, {episode_rows}): {err[:episode_rows].max():.3e}   '
            f'random/perturbed rows: {err[episode_rows:].max():.3e}')
  else:
    print('first action:', np.array2string(np.atleast_2d(action)[0], precision=4, max_line_width=200))
  if args.out:
    np.savez(args.out, action=action.astype(np.float32))
    print('wrote', args.out)


if __name__ == '__main__':
  main()
