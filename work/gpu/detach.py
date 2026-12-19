"""Start a command in its own session, so it outlives the shell that launched it.

Lane S4. The two long jobs here — the RNA-FM forward pass (~23 min) and the
LightGBM sweep (~1 h) — must survive the agent session that starts them. A bare
`&` does not do that: the child stays in the caller's process group and dies with
it. The usual fix is `setsid(1)`, which macOS does not ship, so this makes the
same `setsid(2)` call from Python instead.

Usage:  .venv/bin/python work/gpu/detach.py <logfile> <command> [args...]

Prints the pid and both process-group ids; if they differ, the child is detached.
Poll the logfile; do not block on the pid.
"""

from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    log_path, cmd = sys.argv[1], sys.argv[2:]
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"pid {p.pid}  child pgid {os.getpgid(p.pid)}  launcher pgid "
          f"{os.getpgid(0)}  log {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
