#!/usr/bin/env python3
"""Functional release checks; does not certify paper-level success rates."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(os.environ['INHAND_SOURCE']).resolve()


def run(log, argv, timeout=900):
    print('Running:', ' '.join(map(str, argv)), flush=True)
    with log.open('w') as stream:
        subprocess.run(argv, cwd=str(ROOT), stdout=stream,
                       stderr=subprocess.STDOUT, check=True, timeout=timeout)


def stop(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=25)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise RuntimeError('Simulation did not stop within 25 seconds')
    if process.returncode not in (0, 130):
        raise RuntimeError('Simulation exited with code {}'.format(process.returncode))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/validation')
    parser.add_argument('--seconds', type=int, default=60)
    parser.add_argument('--skip-tasks', action='store_true')
    args = parser.parse_args()
    if args.seconds < 10:
        parser.error('--seconds must be at least 10')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = {'scope': 'functional validation; not paper evaluation', 'passed': False}
    try:
        run(output / 'environment.log', [sys.executable, str(ROOT / 'scripts/check_environment.py')])
        for name, folder in [
            ('high-level', 'high_level/ros2_ws/src/contact_rich_control/test'),
            ('low-level', 'low_level/ros2_ws/src/inhand_lowlevel/leap_ros2/test'),
        ]:
            pattern = 'test_contact_reference.py' if name == 'high-level' else 'test_*.py'
            run(output / (name + '-tests.log'), [sys.executable, '-m', 'unittest',
                'discover', '-s', str(ROOT / folder), '-p', pattern, '-v'])
        summary['tasks'] = {}
        if not args.skip_tasks:
            for name, expected in [('zrot_cube', 200), ('zrot_any_cylinder', 200), ('slider', 140)]:
                filename = 'inhand_ddp_leap_' + name + '.py'
                log = output / (name + '.log')
                run(log, [str(ROOT / 'scripts/run.sh'), 'task', filename])
                text = log.read_text()
                iterations = [int(x) for x in re.findall(r'MPC iter (\d+)', text)]
                if iterations != list(range(expected)):
                    raise RuntimeError(filename + ': incomplete MPC iterations')
                state_lines = '\n'.join(line for line in text.splitlines()
                                         if line.startswith(('q0 ', 'xu ', 'q_ref ', 'xu_ref ')))
                if re.search(r'(?<![a-z])(?:nan|[-+]?inf)(?![a-z])', state_lines, re.I):
                    raise RuntimeError(filename + ': nonfinite printed state')
                summary['tasks'][name] = {'iterations': len(iterations), 'passed': True}
        # Start twice to check cleanup and port reuse. Use the configured default
        # target without replacing it with an easier goal.
        for attempt, seconds in [(1, args.seconds), (2, 10)]:
            folder = output / ('simulation-' + str(attempt))
            folder.mkdir(exist_ok=True)
            env = dict(os.environ, INHAND_RESULTS=str(folder), INHAND_AUTOSTART='1')
            with (folder / 'launcher.log').open('w') as stream:
                process = subprocess.Popen([str(ROOT / 'scripts/run.sh'), 'sim'],
                    cwd=str(ROOT), env=env, stdout=stream, stderr=subprocess.STDOUT)
                try:
                    run(folder / 'probe.log', [sys.executable,
                        str(ROOT / 'scripts/validate_ros.py'), '--seconds', str(seconds),
                        '--output', str(folder / 'metrics.json')], timeout=seconds + 150)
                    if process.poll() is not None:
                        raise RuntimeError('Simulation stopped unexpectedly')
                finally:
                    stop(process)
            # A surviving listener means cleanup did not release the service.
            import socket
            with socket.socket() as sock:
                if sock.connect_ex(('127.0.0.1', int(os.environ['MESHCAT_PORT']))) == 0:
                    raise RuntimeError('MeshCat listener survived simulation shutdown')
        summary['passed'] = True
    except Exception as exc:
        summary['error'] = str(exc)
        raise
    finally:
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Functional checks passed. Results:', output, flush=True)


if __name__ == '__main__':
    main()
