"""Chapter 36: fetch the exam's public data into $SLAM_EXTRA/exam and $SLAM_EXTRA/euroc_heldout.

EuRoC V1_02_medium (task 1, 3 and 4): ETH's research collection serves the Vicon room 1 flights only as one 6.0 GB
archive (vicon_room1.zip). The flight we need is one member of it, V1_02_medium.zip (668 MB), so this script reads the
archive's index and then only that member's bytes with HTTP range requests, and unpacks it. CSAIL.g2o (task 2) comes
from the SE-Sync repository. Every file is checked against the sha256 below before it is used.

    python chapters/36-exam/fetch_data.py
"""
import hashlib
import io
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOM1 = ("https://www.research-collection.ethz.ch/server/api/core/bitstreams/"
         "02ecda9a-298f-498b-970c-b7c44334d880/content", 6042263426)        # vicon_room1.zip, size from the server
MEMBER = "vicon_room1/V1_02_medium/V1_02_medium.zip"
SHA_V102 = "0cf5d44baf7aac5d6d705dfb6c5abdd097139bc95aa252dc0c00c66d479ebfc2"   # fetched 2026-12-19
CSAIL = ("https://raw.githubusercontent.com/david-m-rosen/SE-Sync/master/data/CSAIL.g2o",
         "66d99ac857a9849d814d214a9ebd0d4876d5d40f0a37be9330c1ff6e6e9daaa6")


class _Remote(io.RawIOBase):
    """A read-only, seekable view of a remote file through HTTP Range requests."""

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req, timeout=120).read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    extra = Path(os.environ["SLAM_EXTRA"])
    (extra / "exam").mkdir(parents=True, exist_ok=True)
    g2o = extra / "exam" / "CSAIL.g2o"
    if not g2o.exists():
        urllib.request.urlretrieve(CSAIL[0], g2o)
    assert sha256(g2o) == CSAIL[1], f"{g2o}: sha256 differs from {CSAIL[1]}"
    print(f"{g2o}: ok")

    dest = extra / "euroc_heldout"
    z = dest / "V1_02_medium.zip"
    if not z.exists():
        dest.mkdir(parents=True, exist_ok=True)
        print(f"reading {MEMBER} out of vicon_room1.zip (668 MB) ...", flush=True)
        with zipfile.ZipFile(io.BufferedReader(_Remote(*ROOM1), 1 << 22)) as room, room.open(MEMBER) as src, \
                open(z, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
    assert sha256(z) == SHA_V102, f"{z}: sha256 differs from {SHA_V102}"
    if not (dest / "V1_02_medium" / "mav0").exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(dest / "V1_02_medium")
    print(f"{dest / 'V1_02_medium'}: ok")


if __name__ == "__main__":
    sys.exit(main())
