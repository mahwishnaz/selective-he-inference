#!/usr/bin/env python3
"""Verify the delivered files against their release hashes (not a signature)."""
from pathlib import Path
import hashlib,json,sys
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/"MANIFEST.json").read_text())
failures=[]
for entry in manifest["files"]:
    path=(root/entry["path"]).resolve()
    if not path.is_relative_to(root):
        failures.append({"path":entry["path"],"reason":"path outside checkout"});continue
    if not path.is_file():failures.append({"path":entry["path"],"reason":"missing"});continue
    payload=path.read_bytes()
    if len(payload)!=entry["bytes"] or hashlib.sha256(payload).hexdigest()!=entry["sha256"]:
        failures.append({"path":entry["path"],"reason":"size/hash mismatch"})
print(json.dumps({"checked_files":len(manifest["files"]),"failures":failures,
      "scope":"integrity against this unsigned manifest; no numerical or publisher-authenticity proof"},indent=2))
sys.exit(bool(failures))
