import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parents[1] / 'tasks/pen_spin/training/handoff_20261201/training_workspace.tar.gz'
ARCHIVE_SHA256 = 'b96ca00b46b136fa7d323c79833844048869d4815f2f6f6917193f362e5d8b76'
SOURCE = Path('orcahand_training_workspace/tasks/reorient/wuji-mjlab/src')
TASK = 'OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR'
POLICY = ROOT / 'policy/actor_torchscript.pt'


def unpack_source(directory):
    with ARCHIVE.open('rb') as archive_file:
        if hashlib.file_digest(archive_file, 'sha256').hexdigest() != ARCHIVE_SHA256:
            raise ValueError(f'Training workspace checksum mismatch: {ARCHIVE}')
        archive_file.seek(0)
        with tarfile.open(fileobj=archive_file, mode='r:gz') as archive:
            members = [member for member in archive if Path(member.name).is_relative_to(SOURCE)]
            archive.extractall(directory, members=members, filter='data')
    source = directory / SOURCE
    shutil.copytree(ROOT / 'overlay', source, dirs_exist_ok=True)
    return source


def check_episode(env, policy, torch):
    obs = env.get_observations()
    with torch.no_grad():
        for tick in range(680):
            action = policy(obs)
            if action.shape != (1, 16) or not bool(torch.isfinite(action).all()):
                raise ValueError(f'Invalid actor output at control tick {tick}')
            obs, _, done, _ = env.step(action)
            if bool(done[0]):
                terms = env.unwrapped.termination_manager
                fired = [name for name in terms.active_terms if bool(terms.get_term(name)[0])]
                if tick == 679 and fired == ['reference_end']:
                    print(f'PASS: ftA 10000 completed v3n8 at control tick {tick + 1}.')
                    return
                raise SystemExit(f'Closed-loop episode ended at tick {tick + 1}: {fired}')
    raise SystemExit('Closed-loop episode did not reach reference_end within 680 ticks')


def run(source, headless):
    sys.path.insert(0, str(source))
    import torch
    from tensordict import TensorDict
    import wuji_mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from wuji_mjlab.utils.task_cfg_utils import prepare_task_cfgs

    class CachedObservations(RslRlVecEnvWrapper):
        def get_observations(self):
            # Native viewer queries must not add simulated camera ticks.
            return TensorDict(self.unwrapped.obs_buf, batch_size=[self.num_envs])

    torch.set_num_threads(8)
    config, agent = prepare_task_cfgs(TASK, [], play=True)
    config.scene.num_envs = 1
    config.seed = 7
    config.commands['motion'].debug_vis = False
    simulation = ManagerBasedRlEnv(cfg=config, device='cpu')
    env = CachedObservations(simulation, clip_actions=agent.clip_actions)
    try:
        actor = torch.jit.load(str(POLICY), map_location='cpu').eval()
        simulation.reset(seed=config.seed)
        simulation.obs_buf = simulation.observation_manager.compute()
        motion = simulation.command_manager.get_term('motion')
        if int(motion.trajectory_lengths[0]) != 631:
            raise ValueError('Expected the released 631-frame v3n8 reference')

        def policy(observations):
            return actor(observations['policy'])

        if headless:
            check_episode(env, policy, torch)
        else:
            from mjlab.viewer import NativeMujocoViewer

            NativeMujocoViewer(env, policy, enable_perturbations=False).run()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description='Run the ftA 10000 PenSpin policy in MuJoCo.')
    parser.add_argument('--headless', action='store_true', help='Check one nominal episode on CPU')
    args = parser.parse_args()
    if not ARCHIVE.is_file():
        parser.error(f'The repository training workspace archive is missing: {ARCHIVE}')

    cache = Path(tempfile.gettempdir()) / 'orca-penspin-cache'
    os.environ.setdefault('MPLCONFIGDIR', str(cache / 'mpl'))
    os.environ.setdefault('WARP_CACHE_PATH', str(cache / 'warp'))
    with tempfile.TemporaryDirectory(prefix='orca-penspin-') as tmp:
        run(unpack_source(Path(tmp)), args.headless)


if __name__ == '__main__':
    main()
