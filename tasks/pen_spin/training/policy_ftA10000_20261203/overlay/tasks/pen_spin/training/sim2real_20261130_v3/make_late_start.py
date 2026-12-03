"""Make a late-start copy of a V3 clip2 reference (e.g. v3n -> v3n8: start at source 0.8 s after the trim).

The 2026-12-03 diagnosis (../../../../../eval_20261203/SUMMARY.md) found that every policy stalls
when clip2 starts at its first frame, but v3n completes the whole clip when it starts at source 0.8 s.
This copies the prepared frames from that point on (no re-fitting), so the reference content is
bit-identical to the source variant from the new first frame onward.

Usage (from this directory, with the handoff venv):
  python make_late_start.py --src v3n --dst v3n8 --start-s 0.8
Writes wuji-mjlab/.../data/sim2real_20261130_<dst>/, data/recipe/lab20261130_<dst>_clip2.json and
reports/<dst>_clip_002_preparation.npz (source_frame_for_training sliced the same way).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / 'reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/data'

ap = argparse.ArgumentParser()
ap.add_argument('--src', default='v3n')
ap.add_argument('--dst', default='v3n8')
ap.add_argument('--start-s', type=float, default=0.8, help='source seconds after the clip2 trim')
args = ap.parse_args()

src_root, dst_root = DATA / f'sim2real_20261130_{args.src}', DATA / f'sim2real_20261130_{args.dst}'
src_group, dst_group = f'orcahand_v1_lab20261130_{args.src}', f'orcahand_v1_lab20261130_{args.dst}'
prep = np.load(HERE / f'reports/{args.src}_clip_002_preparation.npz')
src_frames = prep['source_frame_for_training']
k = int(np.searchsorted(src_frames, src_frames[0] + 50 * args.start_s))

clip = np.load(src_root / 'clips' / src_group / 'clip_002.npz')
n = len(clip['reference_qpos'])
assert n == len(src_frames), (n, len(src_frames))
sliced = {key: clip[key][k:] for key in clip.files}
assert all(len(v) == n - k for v in sliced.values())

out_dir = dst_root / 'clips' / dst_group
out_dir.mkdir(parents=True, exist_ok=True)
np.savez(out_dir / 'clip_002.npz', **sliced)
sha = hashlib.sha256((out_dir / 'clip_002.npz').read_bytes()).hexdigest()

src_index = json.loads((src_root / 'clips' / src_group / 'index.json').read_text())
index = dict(src_index, group_id=dst_group, clip_count=1,
             group_name=src_index['group_name'] + f'; starts at source {args.start_s:.2f} s after the clip2 trim (frame {k})',
             clips=[{'clip_id': 'clip_002', 'file': 'clip_002.npz', 'sha256': sha}])
(out_dir / 'index.json').write_text(json.dumps(index, indent=2) + '\n')

refs = json.loads((src_root / 'references.json').read_text())
c2 = refs['clips']['clip_002']
refs['clips'] = {'clip_002': dict(c2, frames=n - k, duration_s=round((n - k) / 50.0, 2), sha256=sha,
                                  trim_start_s=round(c2['trim_start_s'] + (src_frames[k] - src_frames[0]) / 50.0, 4),
                                  late_start=dict(source_variant=args.src, start_frame=k, start_source_s=args.start_s))}
(dst_root / 'references.json').write_text(json.dumps(refs, indent=2) + '\n')

recipe = {'schema': 'wuji_pen_spin_recipe:1', 'clips': [f'{dst_group}/clip_002']}
(DATA / f'recipe/lab20261130_{args.dst}_clip2.json').write_text(json.dumps(recipe, indent=2) + '\n')

np.savez(HERE / f'reports/{args.dst}_clip_002_preparation.npz', **{key: (prep[key][k:] if key == 'source_frame_for_training' else prep[key]) for key in prep.files})
print(f'{args.dst}: frames {k}..{n - 1} of {args.src} ({n - k} frames, {(n - k) / 50:.2f} s), '
      f'source frame {src_frames[k]:.2f}, trim_start_s {refs["clips"]["clip_002"]["trim_start_s"]}, sha {sha[:12]}')
