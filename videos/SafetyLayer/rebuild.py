import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from orca_safety_v2.benchmark import compare_runs, load_scenarios, run_branch


ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT.parents[1] / 'Orca_safety/configs/benchmark.yaml'
MODES = ('off', 'on')


def load_run(path):
    with path.open() as stream:
        header = json.loads(next(stream))
        frames = [row for line in stream if (row := json.loads(line))['event'] == 'frame']
    return header, frames


def save_pair(directory, name, runs):
    (off_header, off), (on_header, on) = runs
    distance = off_header['config']['safe_distance']
    if (off_header['joint_names'] != on_header['joint_names']
            or distance != on_header['config']['safe_distance']
            or len(off) != len(on)
            or any((a['frame'], a['sim_time'], a['q_nominal']) != (b['frame'], b['sim_time'], b['q_nominal'])
                   for a, b in zip(off, on))):
        raise ValueError(f'{name}: OFF and ON logs do not use matched commands, timing and safety settings')

    times = np.array([row['sim_time'] for row in off])
    qpos = np.array([[a['q_measured'], b['q_measured']] for a, b in zip(off, on)])
    clearance = np.array([[a['min_distance_measured'], b['min_distance_measured']] for a, b in zip(off, on)])
    collision = np.array([[a['measured_collision'], b['measured_collision']] for a, b in zip(off, on)])
    if not np.isfinite(qpos).all() or not np.isfinite(clearance).all() or not (np.diff(times) > 0).all():
        raise ValueError(f'{name}: invalid measured states or timestamps')

    directory.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=directory, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            np.savez_compressed(output, times=times, qpos=qpos, clearance=clearance, collision=collision,
                                joint_names=np.array(off_header['joint_names']), safe_distance=distance)
        temporary.chmod(0o644)
        temporary.replace(directory / f'{name}.npz')
    finally:
        temporary.unlink(missing_ok=True)

    collisions = collision.sum(axis=0)
    print(f'{name}: {len(times)} frames, collisions OFF/ON {collisions[0]}/{collisions[1]}, '
          f'ON min {1000 * clearance[:, 1].min():.2f} mm', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Rerun matched MuJoCo experiments and rebuild the playback data.')
    parser.add_argument('--benchmark', type=Path, default=BENCHMARK)
    parser.add_argument('--distance-mm', type=float, default=3.0)
    parser.add_argument('--case', action='append', help='Run only this case; repeat to select more cases')
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    if not np.isfinite(args.distance_mm) or args.distance_mm <= 0:
        parser.error('--distance-mm must be positive and finite')

    scenarios, metadata = load_scenarios(args.benchmark)
    if args.case:
        unknown = set(args.case) - {scenario.name for scenario in scenarios}
        if unknown:
            parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
        scenarios = [scenario for scenario in scenarios if scenario.name in args.case]
    if args.distance_mm / 1000 >= min(scenario.config.activation_distance for scenario in scenarios):
        parser.error('--distance-mm must be smaller than the activation distance of each selected case')

    directory = ROOT / 'data' / f'{args.distance_mm:g}mm'
    for scenario in scenarios:
        config = replace(scenario.config, safe_distance=args.distance_mm / 1000)
        scenario = replace(scenario, config=config)
        with TemporaryDirectory(prefix='orca-safety-rebuild-') as tmp:
            temp = Path(tmp)
            results = {mode: run_branch(scenario, mode, temp, metadata['safety_config_path'], progress=None)
                       for mode in MODES}
            comparison = compare_runs(results)
            if not comparison['fair']:
                errors = [result.get('error', comparison['reason']) for result in results.values()]
                raise SystemExit(f"{scenario.name}: {'; '.join(errors)}")
            save_pair(directory, scenario.name, [load_run(temp / results[mode]['jsonl']) for mode in MODES])


if __name__ == '__main__':
    main()
