"""Verify SHA-256 hashes of model checkpoints against audit/checkpoint_hashes.json."""
import hashlib
import json
import os
import sys

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    hashes_file = 'audit/checkpoint_hashes.json'
    if not os.path.exists(hashes_file):
        print(f"✗ {hashes_file} not found")
        return 1

    with open(hashes_file) as f:
        expected = json.load(f)['models']

    ok = True
    for path, expected_hash in expected.items():
        if not os.path.exists(path):
            print(f"✗ {path}: MISSING")
            ok = False
            continue
        actual = sha256_file(path)
        if actual == expected_hash:
            print(f"✓ {path}: {actual[:16]}...")
        else:
            print(f"✗ {path}: MISMATCH")
            print(f"  expected: {expected_hash[:16]}...")
            print(f"  actual:   {actual[:16]}...")
            ok = False

    return 0 if ok else 1

if __name__ == '__main__':
    sys.exit(main())
