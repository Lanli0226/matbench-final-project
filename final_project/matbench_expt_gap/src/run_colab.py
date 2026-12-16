"""Run the two preparation stages inside an authorized Colab session."""
import json
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from transfer import AUDIT, FINAL, GAP, pack, sha, unpack


def now():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


def checkpoint(work, source, drive, state):
    latest = work / 'result'
    files = {'source.zip': source, 'execution.log': work / 'execution.log',
             'run_state.json': work / 'run_state.json'}
    if latest.exists():
        files.update({f'result/{p.relative_to(latest).as_posix()}': p
                      for p in latest.rglob('*') if p.is_file()})
    created = now()
    name = 'expt-gap-issue10-' + created.replace(':', '').replace('+', '-') + '.zip'
    local, remote = work / name, drive / name
    files['run_state.json'].write_text(json.dumps(state, sort_keys=True) + '\n', encoding='utf-8')
    checksum = pack(local, files, {'kind': 'snapshot', 'created_utc': created})
    pending = remote.with_suffix('.partial')
    shutil.copyfile(local, pending)
    if sha(pending) != checksum:
        raise IOError(f'Drive backup readback failed: {pending}')
    pending.rename(remote)
    if sha(remote) != checksum:
        raise IOError(f'Drive final readback failed: {remote}')
    remote.with_suffix('.sha256').write_text(checksum + '\n', encoding='ascii')
    print(f'BACKUP {created} {state["status"]} SHA256 {checksum} {remote}', flush=True)
    return remote, checksum


def check_checkpoint(result):
    saved = json.loads((result / 'checkpoint.json').read_text(encoding='utf-8'))
    members = {p.relative_to(result).as_posix() for p in result.rglob('*') if p.is_file()}
    expected = {'audit': AUDIT, 'features': FINAL}[saved['stage']]
    if (members != expected | {'checkpoint.json'} or set(saved['files']) != expected
            or any(sha(result / name) != checksum for name, checksum in saved['files'].items())
            or sha(result / 'splits.json') != saved['split_sha256']):
        raise ValueError('Checkpoint changed or is incomplete')
    return saved['stage']


def run(work, source, source_sha, drive, recovery=None, recovery_sha=None):
    if not Path('/content/drive/MyDrive').is_dir() or not drive.is_relative_to('/content/drive/MyDrive'):
        raise RuntimeError('Mount the authorized Google Drive first')
    if not (Path('/content').is_dir() and work.is_relative_to('/content')):
        raise RuntimeError('Use a new work directory under /content')
    work.mkdir()
    drive.mkdir(parents=True, exist_ok=True)
    root = work / 'repo'
    unpack(source, source_sha, root, 'source')
    latest = work / 'result'
    log = work / 'execution.log'
    log.touch()
    completed = None
    if recovery is not None:
        recovered = work / 'recovery'
        unpack(recovery, recovery_sha, recovered, 'snapshot')
        prior = json.loads((recovered / 'run_state.json').read_text(encoding='utf-8'))
        if prior['source_sha256'] != source_sha or sha(recovered / 'source.zip') != source_sha:
            raise ValueError('Recovery must use the original source archive')
        if (recovered / 'result').exists():
            completed = check_checkpoint(recovered / 'result')
            (recovered / 'result').rename(latest)
        shutil.copyfile(recovered / 'execution.log', log)

    guard = threading.Lock()
    finished = threading.Event()
    backup_failures = []
    state = dict(runtime='Google Colab', status='starting', source_sha256=source_sha,
                 run_id=work.name, completed_stage=completed, started_utc=now(), updated_utc=now())

    def snapshot(status):
        state.update(status=status, updated_utc=now())
        return checkpoint(work, source, drive, state)

    def periodic():
        while not finished.wait(300):
            with guard:
                try:
                    snapshot(state['status'])
                except (OSError, ValueError) as exc:
                    backup_failures.append(f'{now()} {exc}')
                    print(f'BACKUP FAILED {backup_failures[-1]}', file=sys.stderr, flush=True)

    with guard:
        snapshot('running')
    thread = threading.Thread(target=periodic, daemon=True)
    thread.start()
    try:
        with log.open('ab', buffering=0) as stream:
            stream.write(f'\n{now()} START from {completed or "source"}\n'.encode())
            subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'uv==0.13.5'],
                           check=True, stdout=stream, stderr=subprocess.STDOUT)
            uv = [sys.executable, '-m', 'uv', '--system-certs', 'run', '--locked',
                  '--python', '3.12', '--project', GAP, 'python']
            for stage in ('audit', 'features'):
                if completed == 'features' or (stage == 'audit' and completed == 'audit'):
                    continue
                with tempfile.TemporaryDirectory(dir=work) as directory:
                    stage_dir = Path(directory) / 'result'
                    if latest.exists():
                        shutil.copytree(latest, stage_dir)
                    subprocess.run([*uv, f'{GAP}/src/prepare.py', stage, '--output', str(stage_dir)],
                                   cwd=root, check=True, stdout=stream, stderr=subprocess.STDOUT)
                    if check_checkpoint(stage_dir) != stage:
                        raise ValueError('Stage receipt mismatch')
                    with guard:
                        if latest.exists():
                            latest.rename(Path(directory) / 'previous')
                        stage_dir.rename(latest)
                        state['completed_stage'] = stage
                        snapshot('running')
            stream.write(f'{now()} COMPLETE\n'.encode())
        with guard:
            state['periodic_backup_failures'] = backup_failures
            return snapshot('complete')
    except BaseException as exc:
        with log.open('a', encoding='utf-8') as stream:
            stream.write(f'{now()} INTERRUPTED {type(exc).__name__}: {exc}\n')
        with guard:
            state['periodic_backup_failures'] = backup_failures
            try:
                snapshot('interrupted')
            except (OSError, ValueError) as backup_error:
                print(f'FINAL BACKUP FAILED {backup_error}', file=sys.stderr, flush=True)
        raise
    finally:
        finished.set()
        thread.join()

