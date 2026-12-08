"""Record and run one experiment, terminating its process group at the time limit."""
import argparse
import datetime
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--log-dir', type=Path, required=True)
p.add_argument('--limit', type=float, default=115)
p.add_argument('command', nargs=argparse.REMAINDER)
a = p.parse_args()
cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
if not cmd:
    p.error('command required')
a.log_dir.mkdir(parents=True, exist_ok=False)
record = {'command': cmd, 'cwd': os.getcwd(), 'limit_seconds': a.limit,
          'started': datetime.datetime.now(datetime.timezone.utc).isoformat()}
(a.log_dir / 'command.json').write_text(json.dumps(record, indent=2) + '\n')
snapshot=a.log_dir/'sources';snapshot.mkdir()
shutil.copy2(__file__,snapshot/'run_bounded.py')
for arg in cmd:
    candidate=Path(arg)
    if candidate.suffix=='.py' and candidate.is_file():
        shutil.copy2(candidate,snapshot/candidate.name)
start = time.monotonic()
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        start_new_session=True)
sel = selectors.DefaultSelector()
sel.register(proc.stdout, selectors.EVENT_READ)
timed_out = False
with (a.log_dir / 'terminal.log').open('wb') as log:
    while sel.get_map():
        if time.monotonic() - start > a.limit and proc.poll() is None:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
        for key, _ in sel.select(timeout=0.2):
            data = os.read(key.fd, 65536)
            if not data:
                sel.unregister(key.fileobj)
                continue
            log.write(data)
            log.flush()
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
proc.wait()
record.update(exit_code=proc.returncode, timed_out=timed_out,
              elapsed_seconds=time.monotonic()-start)
(a.log_dir / 'command.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
sys.exit(124 if timed_out else proc.returncode)
