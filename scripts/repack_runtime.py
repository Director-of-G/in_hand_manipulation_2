#!/usr/bin/env python3
"""Remove bundled MOSEK and attach notices without changing other runtime files."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    original = '2809047abbd67089d8997927ba64c7422836e2ad5af7220c3e269e57e035119a'
    if digest(args.source) != original:
        raise RuntimeError('Expected the original captured runtime archive')
    if args.output.exists():
        raise RuntimeError('Refusing to overwrite output: ' + str(args.output))
    root = Path(__file__).resolve().parent.parent
    removed = []
    with args.output.open('xb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w|', format=tarfile.PAX_FORMAT) as target:
            with tarfile.open(args.source, mode='r|gz') as source:
                for member in source:
                    path = PurePosixPath(member.name)
                    if 'libmosek' in path.name.lower():
                        removed.append(str(path))
                        continue
                    if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir()):
                        raise RuntimeError('Unexpected archive entry: ' + str(path))
                    target.addfile(member, source.extractfile(member) if member.isfile() else None)
            # Preserve exact notices. Generated inventories live outside the
            # archive to avoid a self-referential archive checksum.
            for folder in ['licenses', 'system-libraries', 'common-licenses']:
                for path in sorted((root / 'third_party' / folder).rglob('*')):
                    if path.is_file():
                        name = 'opt/inhand-notices/' + str(path.relative_to(root / 'third_party'))
                        info = target.gettarinfo(str(path), arcname=name)
                        info.uid = info.gid = info.mtime = 0
                        info.uname = info.gname = ''
                        with path.open('rb') as stream:
                            target.addfile(info, stream)
    if removed != ['opt/drake/lib/libmosek64.so.10.0']:
        raise RuntimeError('Unexpected removal list: ' + str(removed))
    result = {'original_sha256': original, 'removed': removed,
              'filename': args.output.name, 'sha256': digest(args.output),
              'scope': 'Original runtime entries preserved except listed library; notices appended.'}
    args.output.with_suffix(args.output.suffix + '.provenance.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
