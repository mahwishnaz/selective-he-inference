"""Two-host benchmark transport. Only use configured, trusted research hosts."""

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess as sp

here = Path(__file__).resolve()
out = here.parents[1] / "net"
pilot = here.parents[2] / "paper3_pilot"


def settings():
    missing = [
        k for k in ("NET_LOCAL", "NET_SSH", "NET_REMOTE") if not os.environ.get(k)
    ]
    if missing:
        raise SystemExit("Set these benchmark variables first: " + ", ".join(missing))
    local = Path(os.environ["NET_LOCAL"]).expanduser().resolve()
    host = os.environ["NET_SSH"]
    remote = os.environ["NET_REMOTE"]
    if not re.fullmatch(
        r"(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9_][a-zA-Z0-9_.-]*", host
    ):
        raise ValueError("Use a trusted SSH alias, hostname or user@host.")
    if (
        not re.fullmatch(r"/[a-zA-Z0-9_./-]+", remote)
        or ".." in Path(remote).parts
        or all(part in ("/", "//") for part in Path(remote).parts)
    ):
        raise ValueError(
            "NET_REMOTE must be a dedicated absolute POSIX directory without spaces."
        )
    if not local.is_dir() or local == Path("/"):
        raise ValueError("NET_LOCAL must point to an existing dedicated directory.")
    return local, host, remote


def upload_models(files):
    local, host, remote = settings()
    if not files:
        raise ValueError("No input cases. Prepare the digit or HAR cases first.")
    for p in files:
        if (
            p.parent != local
            or p.is_symlink()
            or not p.is_file()
            or not re.fullmatch(r"[a-zA-Z0-9_]+\.model", p.name)
        ):
            raise ValueError("Invalid model file")
    sp.run(
        [
            "scp",
            "-q",
            "-o",
            "BatchMode=yes",
            *[str(p) for p in files],
            host + ":" + remote + "/",
        ],
        check=True,
    )


def separate_case(file):
    rows = file.read_text().splitlines(True)
    name, d, n, degree, batches = rows[0].split()
    if name != file.stem or not re.fullmatch(
        r"(?:(?:opt|pen)digits[789]_(?:gap20|fast|precise)|har[789]_(?:direct|learned))",
        name,
    ):
        raise ValueError("Unexpected case name")
    d, n, degree, batches = map(int, (d, n, degree, batches))
    method = name.split("_")[-1]
    shape = {
        "fast": (10, 2),
        "precise": (10, 6),
        "gap20": (20, 2),
        "learned": (12, 2),
        "direct": (30, 2),
    }
    if (
        (n, degree) != shape[method]
        or d != (32 if name.startswith("har") else 64 if name.startswith("opt") else 16)
        or batches != (9 if name.startswith("har") else 8)
    ):
        raise ValueError("Unexpected model or batch dimensions")
    start = 1 + 16 + 1 + n
    stop = start + 2 * 16 * batches
    tail = degree + 10 if method in ("fast", "precise") else 0
    if len(rows) != stop + tail:
        raise ValueError("Refusing to transfer a case with unexpected row counts")
    return (
        name,
        rows[0] + "".join(rows[start:stop]),
        "".join(rows[:start] + rows[stop:]),
    )


def prepare():
    local, _, _ = settings()
    cases = [
        p
        for p in (pilot / "work").glob("*.case")
        if p.stem.split("_")[-1] in ("gap20", "precise", "fast")
    ]
    cases.extend((out.parent / "har").glob("*.case"))
    files = []
    for file in sorted(cases):
        name, client, model = separate_case(file)
        (local / (name + ".client")).write_text(client)
        f = local / (name + ".model")
        f.write_text(model)
        files.append(f)
    upload_models(files)


def trial(tag, depth, scale, towers, names):
    local, host, remote = settings()
    if not names or not all(re.fullmatch(r"[a-zA-Z0-9_]+", i) for i in [tag, *names]):
        raise ValueError("Unexpected experiment name")
    exe = "wide" if tag == "wide" else "equal" if tag == "equal" else "net"
    for p in [local / exe, *[local / (n + ".client") for n in names]]:
        if not p.is_file():
            raise FileNotFoundError(p)
    cpu = int(os.environ.get("NET_CPU_ID", "2"))
    if cpu < 0:
        raise ValueError("NET_CPU_ID must be nonnegative")
    path = out / tag
    path.mkdir(parents=True, exist_ok=True)
    print(tag, names, flush=True)
    cmd = shlex.join(
        [
            "taskset",
            "-c",
            str(cpu),
            "./" + exe,
            str(int(depth)),
            str(int(scale)),
            "server",
            str(int(towers)),
            *[n + ".model" for n in names],
        ]
    )
    args = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "Compression=no",
        host,
        "cd " + shlex.quote(remote) + " && OMP_NUM_THREADS=1 " + cmd,
    ]
    client_args = [
        str(local / exe),
        str(depth),
        str(scale),
        "client",
        str(towers),
        *[str(local / (n + ".client")) for n in names],
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(local), env.get("LD_LIBRARY_PATH")])
    )
    with (path / ("log-" + names[0] + ".csv")).open("w") as log:
        server = sp.Popen(args, stdin=sp.PIPE, stdout=sp.PIPE)
        client = None
        try:
            client = sp.Popen(
                client_args,
                stdin=server.stdout,
                stdout=server.stdin,
                stderr=log,
                cwd=path,
                env=env,
            )
            server.stdout.close()
            server.stdin.close()
            c = client.wait(timeout=300)
            s = server.wait(timeout=30)
            if c != 0 or s != 0:
                raise RuntimeError((tag, c, s))
        finally:
            for process in (client, server):
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait()
            server.stdout.close()
            server.stdin.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for arg in ("--prepare", "--smoke", "--run", "--equal", "--har"):
        modes.add_argument(arg, dest="op", action="store_const", const=arg)
    op = parser.parse_args().op
    if op == "--prepare":
        prepare()
    elif op == "--smoke":
        trial("smoke", 4, 48, 2, ["optdigits7_gap20"])
    elif op == "--run":
        for seed in (7, 8, 9):
            runs = [
                ("matched", 7, 52, 0, ["gap20", "precise"]),
                ("two", 7, 52, 2, ["precise", "gap20"]),
                ("tuned", 4, 48, 2, ["fast", "gap20"]),
            ]
            j = seed - 7
            for tag, d, s, lim, methods in runs[j:] + runs[:j]:
                names = [
                    ds + str(seed) + "_" + method
                    for ds in ("optdigits", "pendigits")
                    for method in methods
                ]
                trial(tag, d, s, lim, names if seed % 2 else names[::-1])
    elif op == "--equal":
        for seed in (7, 8, 9):
            names = [
                ds + str(seed) + "_" + method
                for ds in ("optdigits", "pendigits")
                for method in ("precise", "gap20")
            ]
            trial("equal", 7, 52, 2, names if seed % 2 else names[::-1])
    elif op == "--har":
        trial(
            "har",
            4,
            48,
            0,
            [f"har{i}_{j}" for i in (7, 8, 9) for j in ("learned", "direct")],
        )
    else:
        raise ValueError(op)
