#!/usr/bin/python3
import importlib
import json
import os
from pathlib import Path
import sys
import hashlib

lock = json.loads(Path(__file__).with_name('runtime.json').read_text())
assert sys.version_info[:2] == (3, 8), sys.version
assert sys.prefix != sys.base_prefix, 'Use the project venv'
runtime = Path(os.environ['INHAND_RUNTIME']).resolve()
for name in [*lock['versions'], 'pydrake', 'qsim_cpp', 'contact_ctrl_cpp', 'pygrampc', 'rclpy']:
    module = importlib.import_module(name)
    path = Path(module.__file__).resolve()
    assert runtime in path.parents, (name, str(path))
    version = getattr(module, '__version__', None)
    if name in lock['versions']:
        assert version == lock['versions'][name], (name, version)
    print('{} {} {}'.format(name, version or '', path))
mosek_lock = json.loads(Path(__file__).with_name('mosek.json').read_text())
mosek = Path(os.environ['INHAND_MOSEK']).resolve() / 'libmosek64.so.10.0'
assert not (runtime / 'opt/drake/lib/libmosek64.so.10.0').exists(), 'Use the release runtime without bundled MOSEK'
assert hashlib.sha256(mosek.read_bytes()).hexdigest() == mosek_lock['library_sha256']
loaded = [line for line in Path('/proc/self/maps').read_text().splitlines() if 'libmosek64.so' in line]
assert loaded and all(str(mosek) in line for line in loaded), loaded
print('MOSEK vendor library:', mosek)
print('Runtime checks passed:', sys.executable)
