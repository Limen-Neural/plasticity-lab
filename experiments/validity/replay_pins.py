# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify the pinned inputs used in the cross-model comparison."""

import hashlib
import json

DIGESTS = {
    "synfire": "e8675db15acd72500b2b142ef4052a047ad9920d695d75cc15d6a7a4e1b480d6",
    "mnist": "e8ad58a6c7ece9902f2c0fcb7e81bfcbece5743f9a6645cd44dc2ba831f959a0",
    "nmnist-synfire": "3a206ec4bc3ba18e01899fc59f153e4eb78d195ee5b901c68ae321494c565b62",
    "nmnist-neurocuda": "b7c9b4e748c8bd224789332ab42e32490ed0e3c595e3f186c14fa291145b4f05",
}


def checked(name, data, count):
    digest = hashlib.sha256(data).hexdigest()
    if digest != DIGESTS[name]:
        raise ValueError(f"{name}: expected SHA-256 {DIGESTS[name]}, got {digest}")
    if len(data.splitlines()) != count:
        raise ValueError(f"{name}: expected {count} records")
    return data


def read_json(path):
    return json.loads(path.read_bytes())
