#!/usr/bin/env python3
"""Inventory a fixed runtime archive; this does not grant redistribution rights."""
import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads(Path(__file__).with_name('runtime.json').read_text())
    sha = hashlib.sha256()
    with args.archive.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    if sha.hexdigest() != lock['sha256']:
        raise RuntimeError('Archive does not match scripts/runtime.json')
    packages, notices, binaries = [], [], []
    size = 0
    count = 0
    with tarfile.open(args.archive, mode='r|gz') as archive:
        for member in archive:
            if not member.isfile():
                continue
            count += 1
            size += member.size
            path = PurePosixPath(member.name)
            basename = path.name.lower()
            if path.name in ('METADATA', 'PKG-INFO'):
                metadata = BytesParser().parsebytes(archive.extractfile(member).read())
                if metadata.get('Name'):
                    packages.append({'name': metadata['Name'], 'version': metadata.get('Version'),
                        'declared_license': metadata.get('License'),
                        'license_classifiers': [x for x in metadata.get_all('Classifier', [])
                                                if x.startswith('License ::')],
                        'metadata_path': str(path)})
            elif any(word in basename for word in ('license', 'copying', 'copyright', 'notice')):
                notices.append(str(path))
            elif '.so' in path.name or path.suffix == '.a':
                stream = archive.extractfile(member)
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
                binaries.append({'path': str(path), 'bytes': member.size, 'sha256': digest.hexdigest()})
    result = {'archive': args.archive.name, 'sha256': sha.hexdigest(),
        'platform': lock['platform'], 'file_count': count, 'unpacked_bytes': size,
        'scope': 'Inventory only; license-like filenames include templates and are not proof of coverage.',
        'python_distributions': sorted(packages, key=lambda x: (x['name'].lower(), x['metadata_path'])),
        'license_like_files': sorted(notices), 'native_libraries': sorted(binaries, key=lambda x: x['path'])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print('Inventoried {} distributions, {} libraries, {} license-like files'.format(
        len(packages), len(binaries), len(notices)))


if __name__ == '__main__':
    main()
