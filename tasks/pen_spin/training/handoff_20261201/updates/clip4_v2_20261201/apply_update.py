"""Apply this update to a clean, extracted original handoff. No training is run."""
from pathlib import Path
import argparse
import hashlib
import json


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('--check', action='store_true', help='Check only; do not modify files.')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = args.workspace.resolve(strict=True)
    if root == here or root.is_relative_to(here):
        raise ValueError('Choose the extracted training workspace, not this update directory.')
    metadata = json.loads((here/'UPDATE.json').read_text())
    payload = {}
    for name, entry in metadata['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Invalid relative path: {name}')
        destination = root/relative
        if any(p.is_symlink() for p in [destination, *destination.parents] if p != root.parent):
            raise ValueError(f'Refusing a symlink path: {name}')
        source = here/'workspace'/relative
        blob = source.read_bytes()
        if len(blob) != entry['bytes'] or sha(blob) != entry['sha256']:
            raise ValueError(f'Update file checksum mismatch: {name}')
        current = sha(destination.read_bytes()) if destination.is_file() else None
        if current not in {entry['before_sha256'], entry['sha256']}:
            raise ValueError(f'Existing file differs from expected base/update: {name}. Use a fresh extraction.')
        payload[name] = blob
    final = json.loads(payload['HANDOFF_MANIFEST.json'])
    # Verify all unchanged dependencies before writing any file.
    for name, entry in final['files'].items():
        blob = payload[name] if name in payload else (root/name).read_bytes()
        if len(blob) != entry['bytes'] or sha(blob) != entry['sha256']:
            raise ValueError(f'Workspace dependency differs: {name}. Use a fresh extraction.')
    if args.check:
        print(f'Update and {len(final["files"])} final workspace entries verified; no files changed.')
        return
    for name, blob in payload.items():
        target = root/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
    print(f'Applied {len(payload)} files. Updated clip4 SHA256: {metadata["clip4_sha256"]}. No training started.')


if __name__ == '__main__':
    main()
