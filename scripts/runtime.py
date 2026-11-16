#!/usr/bin/python3
"""Fetch, verify and install the fixed binary runtime into an isolated prefix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

BASE = Path(__file__).resolve().parent

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path)
    p.add_argument('--install', type=Path)
    args = p.parse_args()
    lock = json.loads((BASE / 'runtime.json').read_text())
    archive = args.bundle or Path(os.environ.get('INHAND_BUNDLE', str(BASE.parent / '.cache/inhand' / lock['filename'])))
    archive = archive.resolve()
    if not archive.is_file():
        url = os.environ.get('INHAND_RUNTIME_URL') or lock['url']
        if not url:
            p.error('Binary runtime not found. Download the companion runtime archive and pass --bundle /path/to/' + lock['filename'])
        archive.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=str(archive.parent), prefix='.download-')
        os.close(fd)
        temporary = Path(name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as out:
                shutil.copyfileobj(response, out)
            if digest(temporary) != lock['sha256']:
                raise RuntimeError('Downloaded runtime checksum mismatch')
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    if digest(archive) != lock['sha256']:
        raise RuntimeError('Runtime checksum mismatch: ' + str(archive))
    if args.install:
        target = args.install.resolve()
        marker = target / '.inhand-runtime-sha256'
        if target.exists():
            if marker.is_file() and marker.read_text().strip() == lock['sha256']:
                print(target)
                return
            raise RuntimeError('Existing runtime is not this version; choose an empty INHAND_RUNTIME directory: ' + str(target))
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(dir=str(target.parent), prefix='.runtime-'))
        try:
            with tarfile.open(archive) as tar:
                for member in tar:
                    path = Path(member.name)
                    if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir()):
                        raise RuntimeError('Unsafe runtime archive member: ' + member.name)
                    tar.extract(member, stage)
            (stage / '.inhand-runtime-sha256').write_text(lock['sha256'] + '\n')
            stage.rename(target)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        print(target)
    else:
        print(archive)

if __name__ == '__main__':
    main()
