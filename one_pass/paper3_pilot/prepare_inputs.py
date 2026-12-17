"""Build two small local input archives for the one-pass digit experiments.

The adapter reads the training members of the two UCI digit archives, the
original v1.0.0 freeze manifest, and exactly five JSON files per model. It
does not read the original test examples, gate records or encrypted outputs.
"""

import argparse
import hashlib
import io
from pathlib import Path
import zipfile

TRAINING_HASH = {
    "optdigits": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "pendigits": "e2b9eb9f0d0467e2b64a4816a3420edf2b8043447576f4b84337aba44a9f97d3",
}
FREEZE_HASH = "8c85e0bb2f86eca05ac9228d891e818948db079c407154a7ac58af35299a0212"
MANIFEST = "runs/stage5/SHA256SUMS.freeze"
PREFIX = "selective-he-inference-v1.0.0/SelectiveHE/"
FILES = (
    "model/model.json",
    "model/fast.json",
    "model/precise.json",
    "experiment/public/global_pair_interval.json",
    "experiment/public/precise_global.json",
)


def checked(data, digest, name):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    return data


def pack(items):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, data in items:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return buf.getvalue()


def training(args):
    members = []
    for name, digest in TRAINING_HASH.items():
        parent = f"SelectiveHE/data/raw/{name}.zip"
        if args.starter:
            with zipfile.ZipFile(args.starter) as starter:
                source = io.BytesIO(starter.read(parent))
        else:
            source = getattr(args, name)
        with zipfile.ZipFile(source) as raw:
            member = name + ".tra"
            data = checked(raw.read(member), digest, member)
        members.append((parent, pack([(member, data)])))
    return pack(members)


def reference_files(read):
    manifest = checked(read(MANIFEST), FREEZE_HASH, MANIFEST)
    hashes = {}
    for line in manifest.decode("utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        hashes[name] = digest
    items = []
    for ds in TRAINING_HASH:
        for seed in (7, 8, 9):
            for relative in FILES:
                name = f"runs/stage5/{ds}/seed{seed}/{relative}"
                data = checked(read(name), hashes[name], name)
                items.append((PREFIX + name, data))
    return pack(items)


def references(args):
    if args.release_root:
        root = args.release_root
        if (root / "SelectiveHE").is_dir():
            root = root / "SelectiveHE"
        return reference_files(lambda name: (root / name).read_bytes())
    with zipfile.ZipFile(args.release_zip) as release:
        prefixes = [
            name[:-len(MANIFEST)]
            for name in release.namelist()
            if name == MANIFEST or name.endswith("SelectiveHE/" + MANIFEST)
        ]
        if len(prefixes) != 1:
            raise ValueError("Expected a single v1.0.0 SelectiveHE freeze manifest")
        return reference_files(lambda name: release.read(prefixes[0] + name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--release-root", type=Path, help="Checkout or SelectiveHE directory")
    group.add_argument("--release-zip", type=Path, help="Original v1.0.0 release ZIP")
    parser.add_argument("--starter", type=Path, help="Starter or compatible training-only ZIP")
    for name in TRAINING_HASH:
        parser.add_argument("--" + name, type=Path, help=f"UCI archive containing {name}.tra")
    parser.add_argument("--out", type=Path, required=True, help="Local working directory")
    args = parser.parse_args()
    if args.starter and (args.optdigits or args.pendigits):
        parser.error("Choose --starter or the two separate UCI archives")
    if not args.starter and not (args.optdigits and args.pendigits):
        parser.error("Provide --starter or both --optdigits and --pendigits")

    outputs = (args.out / "training_only.zip", args.out / "reference_only.zip")
    if any(p.exists() for p in outputs):
        parser.error("An output archive exists. Choose a fresh --out directory")
    data = (training(args), references(args))
    args.out.mkdir(parents=True, exist_ok=True)
    for path, content in zip(outputs, data):
        with path.open("xb") as output:
            output.write(content)
        print(hashlib.sha256(content).hexdigest(), path)
    print("Verified two training members and 30 v1.0.0 JSON files against their hashes.")


if __name__ == "__main__":
    main()
