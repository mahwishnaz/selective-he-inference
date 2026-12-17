"""Make a compatible training-only input file from the original UCI digit archives."""

import hashlib
import io
import sys
import zipfile

names = ["optdigits", "pendigits"]
hashes = [
    "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "e2b9eb9f0d0467e2b64a4816a3420edf2b8043447576f4b84337aba44a9f97d3",
]
assert len(sys.argv) == 4, (
    "python3 src/prepare_digits.py optdigits.zip pendigits.zip new_training_only.zip"
)
with zipfile.ZipFile(sys.argv[3], "x") as dest:
    for ds, path, expected in zip(names, sys.argv[1:3], hashes):
        with zipfile.ZipFile(path) as src:
            data = src.read(ds + ".tra")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Training member does not match " + ds)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as inner:
            inner.writestr(ds + ".tra", data)
        dest.writestr("SelectiveHE/data/raw/" + ds + ".zip", buffer.getvalue())
