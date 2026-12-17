"""Run after building wide.cpp on both hosts. Use the same environment as link.py."""

from link import out, settings, trial, upload_models


def main():
    local, _, _ = settings()
    files = []
    for seed in (7, 8, 9):
        for alg, kind in (("rank", "rank"), ("diag", "full"), ("full", "full")):
            name = f"dry{seed}_{alg}"
            a = (
                (out.parent / "wide" / f"dry{seed}_{kind}_b16.case")
                .read_text()
                .splitlines(True)
            )
            _, d, n, degree, batches = a[0].split()
            head = f"{name} {d} {n} {degree} {batches}\n"
            start = 1 + 64 + 1 + int(n)
            if (d, n, degree, batches) != (
                "16",
                "80" if kind == "rank" else "478",
                "2",
                "8",
            ) or len(a) != start + 2 * 16 * int(batches):
                raise ValueError("Unexpected width-64 case dimensions")
            (local / (name + ".client")).write_text(head + "".join(a[start:]))
            gate = (out.parent / "wide" / f"dry{seed}.bin").read_bytes()
            (local / (name + ".client.gate")).write_bytes(
                gate if kind == "rank" else gate[16:494]
            )
            path = local / (name + ".model")
            path.write_text(head + "".join(a[1:start]))
            files.append(path)
    upload_models(files)
    for seed in (7, 8, 9):
        methods = ["rank", "diag", "full"]
        j = seed - 7
        trial("wide", 4, 48, 2, [f"dry{seed}_{s}" for s in methods[j:] + methods[:j]])


if __name__ == "__main__":
    main()
