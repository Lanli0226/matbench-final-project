"""Checkpoint live results and resume once if the same runner stops for TabPFN auth."""
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SOURCE = Path('/content/metal-grouped/final_project/matbench_expt_is_metal')
OUT = Path('/content/issue3-run')
TRAIN = SOURCE/'src/grouped_classifier/train.py'
PYTHON = SOURCE/'environments/classifier_comparison/.venv/bin/python'
TOKEN = Path('/content/issue3-token.txt')
ARCHIVE = Path('/content/issue3-latest.zip')
LOG = Path('/content/issue3-resume.log')


def running_supervisor():
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            command = (entry/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        except (OSError, UnicodeError):
            continue
        if str(TRAIN) in command and str(OUT) in command and '--worker' not in command:
            return int(entry.name),command
    return None


def snapshot(previous):
    if not (OUT/'manifest.json').is_file():
        return previous
    complete = []
    for p in OUT.glob('*/*/*/fold_*/result.json'):
        resources = p.parent/'resources.json'
        if resources.is_file() and json.loads(resources.read_bytes())['exit_code']==0:
            complete.append(p.parent)
    complete_paths = set(complete)
    pending = [p for p in OUT.glob('*/*_tuned/*/fold_*/candidate_[0-9][0-9].json')
               if p.parent not in complete_paths]
    state = (len(complete), len(pending))
    if state==previous or state==(0,0):
        return previous
    temporary = ARCHIVE.with_suffix('.partial')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(OUT/'manifest.json','manifest.json')
        for provenance in ('seeded_jobs.json','seeded_candidates.json'):
            if (OUT/provenance).is_file():
                archive.write(OUT/provenance,provenance)
        for fold in sorted(complete):
            for item in sorted(fold.iterdir()):
                if item.is_file() and not item.name.endswith('.partial'):
                    archive.write(item,item.relative_to(OUT).as_posix())
        for item in sorted(pending):
            archive.write(item,item.relative_to(OUT).as_posix())
    temporary.replace(ARCHIVE)
    print(f'CHECKPOINT {len(complete)} OUTER, {len(pending)} PENDING CANDIDATES',flush=True)
    return state


def watch():
    for _ in range(20):
        current = running_supervisor()
        if current is not None:
            break
        time.sleep(1)
    else:
        raise RuntimeError('Could not locate the authorized supervisor')
    count = 0
    while running_supervisor() == current:
        count = snapshot(count)
        time.sleep(15)
    snapshot(count)


def follow():
    try:
        key = TOKEN.read_text(encoding='utf-8').strip()
    finally:
        TOKEN.unlink(missing_ok=True)
    if not key or '\n' in key:
        raise ValueError('Expected a single authorized PriorLabs token')
    original = running_supervisor()
    if original is None:
        raise RuntimeError('Original issue #3 supervisor is missing')
    pid,command = original
    deadline = float(command[command.index('--deadline')+1])
    print(f'ARMED original PID {pid}, deadline {deadline:.0f}',flush=True)
    count = 0
    while running_supervisor() == original:
        count = snapshot(count)
        time.sleep(15)
    count = snapshot(count)
    if running_supervisor() is not None:
        raise RuntimeError('A different supervisor is present')
    failure = OUT/'official/tabpfn/5910/fold_0/execution.log'
    if not failure.is_file() or 'Human PriorLabs login/license required' not in failure.read_text():
        print('Original supervisor stopped for a reason other than missing TabPFN authorization',flush=True)
        return
    if time.time() >= deadline - 660:
        print('Original deadline reserve reached',flush=True)
        return
    env = dict(os.environ, TABPFN_TOKEN=key, TABPFN_DISABLE_TELEMETRY='1')
    proc = subprocess.Popen(command,env=env)
    del env,key
    print(f'RESUMED auth-only PID {proc.pid}',flush=True)
    while proc.poll() is None:
        count = snapshot(count)
        time.sleep(15)
    snapshot(count)
    print(f'RESUMED EXIT {proc.returncode}',flush=True)
    sys.exit(proc.returncode)


if __name__=='__main__':
    if '--watch-only' in sys.argv:
        watch()
    elif '--follow' in sys.argv:
        follow()
    else:
        if LOG.exists():
            raise FileExistsError(LOG)
        with LOG.open('x') as log:
            child = subprocess.Popen([sys.executable,__file__,'--follow'], stdin=subprocess.DEVNULL,
                                     stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(f'Checkpoint and authorization monitor started: PID {child.pid}')
