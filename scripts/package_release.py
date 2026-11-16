#!/usr/bin/env python3
"""Prepare checksummed runtime, notice and corresponding-source release assets."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def pack(output, files):
    with output.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w|', format=tarfile.PAX_FORMAT) as tar:
            for name, path in sorted(files.items()):
                info = tar.gettarinfo(str(path), arcname=name)
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ''
                info.mode = 0o644
                with path.open('rb') as stream:
                    tar.addfile(info, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources-dir', type=Path, default=ROOT / '.cache/release-sources')
    args = parser.parse_args()
    output = ROOT / 'dist'
    output.mkdir(exist_ok=True)
    lock = json.loads((ROOT / 'scripts/runtime.json').read_text())
    runtime = output / lock['filename']
    if not runtime.is_file() or digest(runtime) != lock['sha256']:
        raise RuntimeError('Place the verified release runtime in dist/ first')
    drake = json.loads((ROOT / 'third_party/drake-source-provenance.json').read_text())
    pip = json.loads((ROOT / 'third_party/pip-source-provenance.json').read_text())
    sources = {}
    for item in [*drake['components'], *drake['build_recipes'], *pip.values()]:
        relative = Path(item['filename'])
        if relative.is_absolute() or '..' in relative.parts:
            raise RuntimeError('Invalid source filename')
        path = args.sources_dir / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=str(path.parent)) as stage:
                temporary = Path(stage) / 'download'
                with urllib.request.urlopen(item['url'], timeout=60) as response, temporary.open('wb') as stream:
                    shutil.copyfileobj(response, stream)
                if digest(temporary) != item['sha256']:
                    raise RuntimeError('Source download checksum mismatch: ' + item['filename'])
                temporary.replace(path)
        if digest(path) != item['sha256']:
            raise RuntimeError('Source checksum mismatch: ' + str(path))
        sources[str(relative)] = path
    for name in ['SOURCES.md', 'drake-source-provenance.json', 'pip-source-provenance.json',
                 'system-library-provenance.json']:
        sources[name] = ROOT / 'third_party' / name
    notices = {str(p.relative_to(ROOT)): p for p in (ROOT / 'third_party').rglob('*') if p.is_file()}
    notices['THIRD_PARTY_NOTICES.md'] = ROOT / 'THIRD_PARTY_NOTICES.md'
    notice_archive = output / 'inhand-third-party-notices-r2.tar.gz'
    source_archive = output / 'inhand-third-party-sources-r2.tar.gz'
    pack(notice_archive, notices)
    pack(source_archive, sources)
    assets = [runtime, notice_archive, source_archive]
    (output / 'SHA256SUMS').write_text(''.join(digest(p) + '  ' + p.name + '\n' for p in assets))
    for path in assets:
        print('{} ({} bytes)'.format(path, path.stat().st_size))


if __name__ == '__main__':
    main()
