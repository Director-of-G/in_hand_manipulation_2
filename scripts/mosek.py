#!/usr/bin/python3
"""Fetch the fixed MOSEK library directly from its vendor into a private cache."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', required=True, type=Path)
    parser.add_argument('--archive', type=Path, help='Previously downloaded vendor archive (offline use)')
    args = parser.parse_args()
    lock = json.loads(Path(__file__).with_name('mosek.json').read_text())
    target = args.install.resolve()
    target.mkdir(parents=True, exist_ok=True)
    library = target / Path(lock['library_member']).name
    license_file = target / 'mosek-eula.pdf'

    def ready():
        if library.is_file() and license_file.is_file():
            if sha256(library) != lock['library_sha256']:
                raise RuntimeError('Cached MOSEK library checksum mismatch: ' + str(library))
            return True
        return False

    # A completed shared cache can also be mounted read-only for offline runs.
    if ready():
        return
    with (target / '.install.lock').open('a') as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        if ready():
            return
        archive = args.archive or target / ('mosek-' + lock['version'] + '.tar.bz2')
        if not archive.is_file():
            if args.archive:
                raise RuntimeError('Vendor archive does not exist: ' + str(archive))
            print('Downloading MOSEK {} directly from mosek.com (first use).'.format(lock['version']), flush=True)
            print('Vendor terms: https://www.mosek.com/products/license-agreement/', flush=True)
            fd, name = tempfile.mkstemp(dir=str(target), prefix='.download-')
            os.close(fd)
            temporary = Path(name)
            try:
                with urllib.request.urlopen(lock['url'], timeout=60) as response, temporary.open('wb') as out:
                    shutil.copyfileobj(response, out)
                if sha256(temporary) != lock['archive_sha256']:
                    raise RuntimeError('MOSEK download checksum mismatch')
                temporary.replace(archive)
            finally:
                temporary.unlink(missing_ok=True)
        if sha256(archive) != lock['archive_sha256']:
            raise RuntimeError('MOSEK vendor archive checksum mismatch')
        stage = Path(tempfile.mkdtemp(dir=str(target), prefix='.install-'))
        try:
            with tarfile.open(archive) as tar:
                for member_name, filename in [(lock['library_member'], library.name),
                                               (lock['license_member'], license_file.name)]:
                    member = tar.getmember(member_name)
                    if not member.isfile():
                        raise RuntimeError('Expected a regular vendor file: ' + member_name)
                    with tar.extractfile(member) as source, (stage / filename).open('wb') as output:
                        shutil.copyfileobj(source, output)
            if sha256(stage / library.name) != lock['library_sha256']:
                raise RuntimeError('MOSEK library checksum mismatch')
            (stage / license_file.name).replace(license_file)
            (stage / library.name).replace(library)
            (target / 'version.txt').write_text(lock['version'] + '\n')
        finally:
            shutil.rmtree(stage)
        print('MOSEK cached in ' + str(target), flush=True)


if __name__ == '__main__':
    main()
