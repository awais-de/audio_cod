#!/usr/bin/env python3
"""
Download the pre-trained checkpoints and put them where the scripts expect them.

Files listed in checkpoints_manifest.json are fetched from the project's Zenodo
record, verified by SHA-256, and stored as checkpoints_active/<name>/best.pt.
Files that are already present and correct are skipped, so the command can be
re-run after an interruption. Needs no packages beyond Python itself.

  python scripts/download_checkpoints.py                   # Phase G, the default model
  python scripts/download_checkpoints.py --set main        # main results and NC ablation
  python scripts/download_checkpoints.py --set dimension   # dimension ablation
  python scripts/download_checkpoints.py --set all         # everything
  python scripts/download_checkpoints.py --list            # files, sizes and local status
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.certificates import ensure_certificates
from src.paths import get_checkpoint_paths

MANIFEST = PROJECT_ROOT / 'checkpoints_manifest.json'
CHUNK = 1 << 20
ATTEMPTS = 3
SETS = {
    'default': 'Phase G, the default model',
    'main': 'main results and NC ablation',
    'dimension': 'dimension ablation (16 / 32 / 64)',
    'all': 'everything, including the base model and two superseded ablations',
}


def select(files, name):
    if name == 'all':
        return files
    if name == 'default':
        return [f for f in files if f.get('default')]
    return [f for f in files if f['set'] == name]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def status(entry, root: Path) -> str:
    """'ok', 'missing', or 'different' if another file occupies the path."""
    path = root / entry['path']
    if not path.exists():
        return 'missing'
    same = path.stat().st_size == entry['size'] and sha256(path) == entry['sha256']
    return 'ok' if same else 'different'


def fetch(url: str, entry, target: Path):
    """Download to a temporary file; move it into place only once verified."""
    part = target.with_name(target.name + '.part')
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            digest, done, shown = hashlib.sha256(), 0, -1
            with urllib.request.urlopen(url, timeout=60) as response, open(part, 'wb') as out:
                while chunk := response.read(CHUNK):
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    percent = min(100, 100 * done // entry['size'])
                    if sys.stdout.isatty() and percent != shown:
                        print(f'\r      {percent:3d}%', end='', flush=True)
                        shown = percent
            if sys.stdout.isatty():
                print('\r', end='')
            if digest.hexdigest() != entry['sha256']:
                raise ValueError('checksum does not match, the download is damaged or incomplete')
            part.replace(target)
            return
        except (OSError, ValueError) as e:
            part.unlink(missing_ok=True)
            permanent = isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410)
            if permanent or attempt == ATTEMPTS:
                raise
            print(f'      {e}; retrying ({attempt + 1}/{ATTEMPTS})', flush=True)
            time.sleep(5 * attempt)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=SETS, default='default', dest='set_name',
                   help='; '.join(f'{k}: {v}' for k, v in SETS.items()))
    p.add_argument('--list', action='store_true',
                   help='show every file with its size and local status, then exit')
    p.add_argument('--checkpoint-dir', type=Path, default=None,
                   help='destination folder (default: checkpoints_active/)')
    p.add_argument('--overwrite', action='store_true',
                   help='replace local files that differ from the published ones')
    p.add_argument('--record', default=None,
                   help='record URL to download from (default: the one in the manifest)')
    args = p.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    root = args.checkpoint_dir or get_checkpoint_paths()['root']

    if args.list:
        for f in manifest['files']:
            print(f"{status(f, root):<10}{f['set']:<11}{f['size'] / 1e6:>5.0f} MB  "
                  f"{f['file']}  ->  {f['path']}")
        return 0

    selected = select(manifest['files'], args.set_name)
    states = {f['file']: status(f, root) for f in selected}
    todo = [f for f in selected if states[f['file']] == 'missing'
            or (states[f['file']] == 'different' and args.overwrite)]
    kept = [f for f in selected if states[f['file']] == 'different' and not args.overwrite]

    print(f"{SETS[args.set_name]}: {len(selected)} file(s), {len(todo)} to download "
          f"({sum(f['size'] for f in todo) / 1e6:.0f} MB)")
    for f in kept:
        print(f"  kept  {root / f['path']}\n"
              f"        differs from the published file; use --overwrite to replace it")

    record = args.record or manifest['record']
    if todo and not record:
        print('The checkpoints are not published yet, so there is no download address.\n'
              'Pass --record with the URL of a Zenodo record that holds them.')
        return 1

    ensure_certificates()
    failed = 0
    for i, f in enumerate(todo, 1):
        print(f"  [{i}/{len(todo)}] {f['file']}  ({f['size'] / 1e6:.0f} MB)", flush=True)
        try:
            fetch(f"{record.rstrip('/')}/files/{f['file']}?download=1", f, root / f['path'])
        except (OSError, ValueError) as e:
            print(f'      failed: {e}')
            failed += 1

    if failed:
        print(f'\n{failed} file(s) failed. Run the same command again to retry only those.')
    elif not kept:
        print(f'All files are present and verified in {root}')
    return 1 if failed or kept else 0


if __name__ == '__main__':
    sys.exit(main())
