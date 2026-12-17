"""Two-host transport reused by run_net.py."""

import os
import re
import shlex
import subprocess as sp
from pathlib import Path

here = Path(__file__).resolve()
out = here.parents[1] / "he"
for key in ("NET_LOCAL", "NET_SSH", "NET_REMOTE"):
    if not os.environ.get(key):
        raise SystemExit(f"Set {key} as described in paper3_deep/README.txt.")
local = Path(os.environ["NET_LOCAL"]).expanduser().resolve()
if not os.access(local / "net", os.X_OK):
    raise SystemExit("Compile and install net in NET_LOCAL before acquisition.")
host = os.environ["NET_SSH"]
remote = os.environ["NET_REMOTE"]
if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", host):
    raise SystemExit("Use an SSH host alias or user@host in NET_SSH.")
if (
    not re.fullmatch(r"/[A-Za-z0-9_./-]+", remote)
    or ".." in Path(remote).parts
    or not remote.strip("/")
    or local == Path("/")
):
    raise SystemExit(
        "NET_REMOTE must be an absolute directory without spaces or parent traversal."
    )
cpu = os.environ.get("NET_CPU_ID", os.environ.get("NET_CPU", "2"))
if cpu and not cpu.isdecimal():
    raise SystemExit(
        "Set NET_CPU_ID to one CPU index, or leave it empty to disable affinity."
    )
pin = f"taskset -c {cpu} " if cpu else ""


def trial(tag, depth, scale, towers, names):
    path = out / tag
    path.mkdir(exist_ok=True, parents=True)
    print(tag, names, flush=True)
    # Two unidirectional pipes. No proxy buffers or files for serialized keys.
    read_c, write_s = os.pipe()
    read_s, write_c = os.pipe()
    exe = "wide" if tag == "wide" else ("equal" if tag == "equal" else "net")
    args = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "Compression=no",
        host,
        "cd "
        + shlex.quote(remote)
        + f" && OMP_NUM_THREADS=1 {pin}./{exe} "
        + f"{depth} {scale} server {towers} "
        + shlex.join([i + ".model" for i in names]),
    ]
    server = sp.Popen(args, stdin=read_s, stdout=write_s)
    with (path / ("log-" + names[0] + ".csv")).open("w") as log:
        client = sp.Popen(
            [
                str(local / exe),
                str(depth),
                str(scale),
                "client",
                str(towers),
                *[str(local / (i + ".client")) for i in names],
            ],
            stdin=read_c,
            stdout=write_c,
            stderr=log,
            cwd=path,
            env=os.environ
            | {
                "LD_LIBRARY_PATH": os.pathsep.join(
                    filter(None, [str(local), os.environ.get("LD_LIBRARY_PATH")])
                ),
                "OMP_NUM_THREADS": "1",
            },
        )
        for fd in (read_c, write_s, read_s, write_c):
            os.close(fd)
        c = client.wait(timeout=300)
        s = server.wait(timeout=30)
        if c != 0 or s != 0:
            raise RuntimeError((tag, c, s))
