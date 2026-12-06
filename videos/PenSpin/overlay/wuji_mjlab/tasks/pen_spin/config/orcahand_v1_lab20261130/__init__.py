"""Separate task IDs: old training configurations and data remain unchanged."""
from pathlib import Path

from mjlab.tasks.registry import register_mjlab_task

from wuji_mjlab.rl.runner import WujiOnPolicyRunner
from wuji_mjlab.tasks.pen_spin.config.orcahand_v1 import _rl_cfg
from .env_cfgs import orcahand_lab_env_cfg

for selection, label in [('clip2','Clip2'),('clip4','Clip4'),('clip2_clip4','Clip2Clip4')]:
  task_id = f'OrcaHandV1_PenSpin_Lab20261130_{label}_DR'
  register_mjlab_task(
    task_id=task_id,
    env_cfg=orcahand_lab_env_cfg(selection=selection),
    play_env_cfg=orcahand_lab_env_cfg(selection=selection, play=True),
    rl_cfg=_rl_cfg(f'PenSpin_Lab20261130_{label}_DR'),
    runner_cls=WujiOnPolicyRunner,
  )

register_mjlab_task(
  task_id='OrcaHandV1_PenSpin_Lab20261130v2_Clip2_DR',
  env_cfg=orcahand_lab_env_cfg(selection='clip2', version='v2'),
  play_env_cfg=orcahand_lab_env_cfg(selection='clip2', play=True, version='v2'),
  rl_cfg=_rl_cfg('PenSpin_Lab20261130v2_Clip2_DR'),
  runner_cls=WujiOnPolicyRunner,
)

# V3 speed ladder (tasks/pen_spin/training/sim2real_20261130_v3): same PPO, rewards, DR and
# measured servo as V2; only the reference data differ. v3o original timing, v3n/v3d/v3s
# retimed to the nominal / slowest-randomized / V1 servo budgets. Registered only when the
# prepared data are present, so a checkout without them still imports.
_DATA = Path(__file__).resolve().parents[2] / 'data'
# v3n8: v3n clip2 starting at source 0.8 s after the trim (training/sim2real_20261130_v3/make_late_start.py).
for version in ('v3o', 'v3n', 'v3d', 'v3s', 'v3n8'):
  if not (_DATA / f'sim2real_20261130_{version}/references.json').is_file():
    continue
  for selection, label in [('clip2', 'Clip2'), ('clip4', 'Clip4'), ('clip2_clip4', 'Clip2Clip4')]:
    if not (_DATA / f'recipe/lab20261130_{version}_{selection}.json').is_file():
      continue
    register_mjlab_task(
      task_id=f'OrcaHandV1_PenSpin_Lab20261130{version}_{label}_DR',
      env_cfg=orcahand_lab_env_cfg(selection=selection, version=version),
      play_env_cfg=orcahand_lab_env_cfg(selection=selection, play=True, version=version),
      rl_cfg=_rl_cfg(f'PenSpin_Lab20261130{version}_{label}_DR'),
      runner_cls=WujiOnPolicyRunner,
    )
