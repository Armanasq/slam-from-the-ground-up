"""Fetch the course's extra datasets into $SLAM_EXTRA and check every byte against a recorded sha256.

Generalises chapters/36-exam/fetch_data.py. One entry per sequence in ENTRIES:
    url, size   the archive on the server and its Content-Length (checked before any read)
    member      one archive member (EuRoC: the flight's own zip inside ETH's per-room zip), or
    prefix      every member under a path (KITTI: one sequence's PNGs inside the 22 GB odometry zip), or
    neither     the whole file (TUM tgz, KITTI poses zip)
    sha256      of the fetched file, or for `prefix` the tree digest of the extracted files (see tree_sha256)
    dest        where it goes under $SLAM_EXTRA
Members are read out of the remote zip with HTTP range requests, so only the bytes of the wanted sequence travel.
zipfile checks each member's CRC-32 from the archive's own central directory as it reads. Idempotent: an entry whose
destination exists and matches its sha256 is skipped. An entry with sha256=None prints the value to record here.

    set -a; source .env.local; set +a            # or: export SLAM_EXTRA=/folder/for/the/data
    python tools/fetch_data.py --list            # the names and their sizes; nothing is fetched
    python tools/fetch_data.py name ...          # the named ones
    python tools/fetch_data.py --all             # every entry
"""
import argparse
import hashlib
import http.client
import io
import os
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

ETH = "https://www.research-collection.ethz.ch/server/api/core/bitstreams/"
ROOM1 = (ETH + "02ecda9a-298f-498b-970c-b7c44334d880/content", 6042263426)   # vicon_room1.zip, MD5 5ce06b40...
ROOM2 = (ETH + "ea12bc01-3677-4b4c-853d-87c7870b8c44/content", 6013384949)   # vicon_room2.zip, MD5 c6347f4e...
HALL = (ETH + "7b2419c1-62b5-4714-b7f8-485e5fe3e5fe/content", 12683729426)   # machine_hall.zip, MD5 363f5c25...
KITTI = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
GRAY = (KITTI + "data_odometry_gray.zip", 23166524501)
POSES = (KITTI + "data_odometry_poses.zip", 1309620)
SCANS = (KITTI + "data_odometry_velodyne.zip", 84786535790)
CALIB = (KITTI + "data_odometry_calib.zip", 600238)
TUM = "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_{}.tgz"


def _euroc(seq, room, roomdir):
    return dict(name=seq, url=room[0], size=room[1], member=f"{roomdir}/{seq}/{seq}.zip",
                dest=f"euroc/{seq}.zip", unpack=f"euroc/{seq}")


ENTRIES = [
    # EuRoC (Burri et al., IJRR 2016). V1_02_medium is the chapter 36 exam flight: chapters/36-exam/fetch_data.py.
    {**_euroc("V2_01_easy", ROOM2, "vicon_room2"),
     "sha256": "06875e7591a883c7bfadc4604c41dce4837a475fe272e0337650141bc9530262"},
    {**_euroc("V2_02_medium", ROOM2, "vicon_room2"),
     "sha256": "6bbaae64fa28d888533f8659284d5a7b4cd0278ec8f5d2548a919e296518edd2"},
    {**_euroc("V2_03_difficult", ROOM2, "vicon_room2"),
     "sha256": "98f78ae99e35a93af3f641c62d29d8826a63d013ffa89263a363ab03aab4ad7e"},
    {**_euroc("V1_01_easy", ROOM1, "vicon_room1"),
     "sha256": "a920fe5b5e69a6ad19b32f1cfaf90ac2f59d45dfd1ca18cc9722e07684ba45fa"},
    {**_euroc("V1_03_difficult", ROOM1, "vicon_room1"),
     "sha256": "3a29beda3c9467dcab08bfa181ed924c3397c2bdb3a780baaef6eb12955d82a4"},
    {**_euroc("MH_01_easy", HALL, "machine_hall"),
     "sha256": "5f4ecbc563e7bf04950efab76fc3b14e126d4c91a1dd1134c33124fe18a4bfc6"},
    {**_euroc("MH_03_medium", HALL, "machine_hall"),
     "sha256": "0f1707dfd6c9cda2c38302f4f7a47abb9a01a622a515dcbd6863730f0990f442"},
    # KITTI odometry (Geiger et al., CVPR 2012): grayscale stereo, times.txt, calib.txt of one sequence; poses zip whole.
    # The gray zip's calib.txt lacks Tr (T_cam0_velo, needed by slamfoundry.datasets.kitti_calib): calib.txt comes from
    # data_odometry_calib.zip instead (its P0..P3 are byte-equal to the gray zip's; tools/smoke_fetch_data.py checks).
    *[dict(name=f"kitti_{s}", url=GRAY[0], size=GRAY[1], prefix=f"dataset/sequences/{s}/", strip="dataset/sequences/",
           exclude=("calib.txt",), dest="kitti", sha256=h) for s, h in (
        ("05", "06a4ebdb9ee084d0698e018d7a8d13f8ca1de2c5cdc475bb9cf97fdb8abb35d2"),
        ("06", "c6b7c43f49b33846f23a06d6e11d0c0eec8af805e53b1388631283b6fb5efb64"),
        ("07", "79789c1d0e797dbd8b84ad5a81cd341f8e7e153f2b223ace32958690bbeae520"))],
    *[dict(name=f"kitti_{s}_velodyne", url=SCANS[0], size=SCANS[1], prefix=f"dataset/sequences/{s}/velodyne/", strip="dataset/sequences/",
           dest="kitti", sha256=h) for s, h in (
        ("05", "3bf37150a133831b0d36e96bd6ddb1b14a6c848d2a70196b36a33303d7da3516"),
        ("06", "d897dd1cf4029e464784152eff7c99b9c046173c3943d932879e8b01ee237837"),
        ("07", "8905a6311746fd59f5a0744efb30df59b8f3cc5023436737a3ef20112c772574"))],
    dict(name="kitti_calib", url=CALIB[0], size=CALIB[1], dest="kitti/data_odometry_calib.zip",
         sha256="fa45d2bbff828776e6df689b161415fb7cd719345454b6d3567c2ff81fa4d075",
         place={f"dataset/sequences/{s}/calib.txt": f"kitti/{s}/calib.txt" for s in ("05", "06", "07")}),
    dict(name="kitti_poses", url=POSES[0], size=POSES[1], dest="kitti/data_odometry_poses.zip",
         sha256="a969190799bb3fc4a15f5f0675b1ee6b7067292599b3269bdafc1e5ba883b9e1",
         place={f"dataset/poses/{s}.txt": f"kitti/{s}/poses.txt" for s in ("05", "06", "07")}),
    # TUM RGB-D (Sturm et al., IROS 2012), dynamic objects category. NOT FETCHED YET: cvg.cit.tum.de unreachable on
    # 2026-12-21 (connection timed out); size and sha256 to be recorded on the first successful fetch.
    *[dict(name=f"tum_{s}", url=TUM.format(s), size=None, dest=f"tum/rgbd_dataset_freiburg3_{s}.tgz",
           unpack="tum", sha256=None) for s in ("walking_rpy", "sitting_xyz")],
]


class _Remote(io.RawIOBase):
    """A read-only, seekable view of a remote file through HTTP Range requests (retried on transient errors)."""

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
        for k in range(8):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    assert r.status == 206, f"{self.url}: range request answered {r.status}"
                    data = r.read()
                assert len(data) == end - self.pos + 1, f"short read {len(data)} of {end - self.pos + 1}"
                break
            except (OSError, http.client.HTTPException, AssertionError) as e:   # IncompleteRead is not an OSError
                if k == 7:
                    raise
                print(f"  retry {k + 1} after {e!r}", flush=True)
                time.sleep(2 ** k)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def content_length(url):
    """The server's size of the whole file: the total of a 1-byte range answer (ETH's HEAD carries no Content-Length)."""
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=120) as r:
        assert r.status == 206, f"{url}: range request answered {r.status}"
        return int(r.headers["Content-Range"].rsplit("/", 1)[1])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_sha256(root, names):
    """sha256 over the lines '<name>  <sha256 of root/name>' for the sorted names (the archive members extracted)."""
    lines = [f"{n}  {sha256(Path(root) / n)}\n" for n in sorted(names)]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def _check(e, got):
    if e["sha256"] is None:
        print(f"  RECORD {e['name']}: sha256 {got}")
    else:
        assert got == e["sha256"], f"{e['name']}: sha256 {got} differs from recorded {e['sha256']}"


def _member(url, size, name, out):
    """One member of a remote zip into `out`. Its raw (compressed) bytes go to `out`.raw with resumable range reads;
    then they are inflated here and checked against the CRC-32 and size in the archive's central directory."""
    remote = _Remote(url, size)
    with zipfile.ZipFile(io.BufferedReader(remote, 1 << 20)) as z:
        info = z.getinfo(name)
    assert info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED), f"{name}: method {info.compress_type}"
    remote.seek(info.header_offset)
    head = bytearray(30)
    remote.readinto(head)
    assert head[:4] == b"PK\x03\x04", f"{name}: no local header at {info.header_offset}"
    start = info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
    raw = out.with_suffix(out.suffix + ".raw")
    have = raw.stat().st_size if raw.exists() else 0
    print(f"  reading {name} ({info.compress_size / 1e6:.0f} MB, {have / 1e6:.0f} MB already here)", flush=True)
    remote.seek(start + have)
    buf = bytearray(16 << 20)
    with open(raw, "ab") as dst:
        while have < info.compress_size:
            n = remote.readinto(memoryview(buf)[:min(len(buf), info.compress_size - have)])
            dst.write(buf[:n])
            have += n
    inflate = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    crc, n = 0, 0
    with open(raw, "rb") as src, open(out, "wb") as dst:
        for block in iter(lambda: src.read(1 << 22), b""):
            block = inflate.decompress(block) if inflate else block
            crc, n = zlib.crc32(block, crc), n + len(block)
            dst.write(block)
        if inflate:
            tail = inflate.flush()
            crc, n = zlib.crc32(tail, crc), n + len(tail)
            dst.write(tail)
    assert (crc, n) == (info.CRC, info.file_size), f"{name}: crc/size {crc:08x}/{n}, archive {info.CRC:08x}/{info.file_size}"
    raw.unlink()


def fetch(e, extra):
    size = content_length(e["url"])
    assert e["size"] in (None, size), f"{e['name']}: server Content-Length {size} != recorded {e['size']}"
    print(f"{e['name']}: server Content-Length {size}", flush=True)
    if "prefix" in e:                     # many members -> a directory; digest of the extracted tree
        seqdir = extra / e["dest"] / e["prefix"][len(e["strip"]):]
        if not (seqdir / ".complete").exists():
            with zipfile.ZipFile(io.BufferedReader(_Remote(e["url"], size), 64 << 20)) as z:
                infos = sorted((i for i in z.infolist() if i.filename.startswith(e["prefix"]) and not i.is_dir()
                                and i.filename[len(e["prefix"]):] not in e.get("exclude", ())),
                               key=lambda i: i.header_offset)   # archive order: the buffer serves them sequentially
                print(f"  {len(infos)} members, {sum(i.compress_size for i in infos) / 1e9:.2f} GB", flush=True)
                for n, i in enumerate(infos):
                    out = extra / e["dest"] / i.filename[len(e["strip"]):]
                    out.parent.mkdir(parents=True, exist_ok=True)
                    if out.exists() and out.stat().st_size == i.file_size and zlib.crc32(out.read_bytes()) == i.CRC:
                        continue                               # here since an earlier, interrupted run
                    with z.open(i) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 22)
                    if n % 500 == 0:
                        print(f"  {n}/{len(infos)}", flush=True)
            (seqdir / ".complete").write_text("".join(i.filename[len(e["prefix"]):] + "\n" for i in infos))
        names = (seqdir / ".complete").read_text().split()
        print(f"  {len(names)} files in the tree digest", flush=True)
        _check(e, tree_sha256(seqdir, names))
        return
    f = extra / e["dest"]
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_suffix(f.suffix + ".part")
        if "member" in e:
            _member(e["url"], size, e["member"], part)
        else:
            urllib.request.urlretrieve(e["url"], part)
            assert part.stat().st_size == size, f"{part}: {part.stat().st_size} bytes, server said {size}"
        part.rename(f)
    _check(e, sha256(f))
    for member, target in e.get("place", {}).items():      # single members to fixed paths (KITTI <seq>/poses.txt)
        (extra / target).parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(f) as z:
            (extra / target).write_bytes(z.read(member))
    if "unpack" in e:
        out = extra / e["unpack"]
        if f.suffix == ".zip":
            if not (out / "mav0").exists():
                with zipfile.ZipFile(f) as z:
                    z.extractall(out)
        else:
            if not (out / f.name.removesuffix(".tgz")).exists():
                with tarfile.open(f) as t:
                    t.extractall(out, filter="data")


def size_of(e):
    """What the entry records, in words. A `member` or a `prefix` is a part of the archive, whose own size is not recorded."""
    if e["size"] is None:
        return "size not recorded"
    size = f"{e['size'] / 1e9:.1f} GB" if e["size"] >= 1e9 else f"{e['size'] / 1e6:.1f} MB"
    return f"part of the {size} archive" if "member" in e or "prefix" in e else size


def main(argv):
    p = argparse.ArgumentParser(prog="python tools/fetch_data.py", description="Fetch datasets into the folder named by SLAM_EXTRA and check their sha256.",
                                epilog="Nothing is fetched without names or --all. The data keep the terms of those who publish them.")
    p.add_argument("names", nargs="*", metavar="NAME", help="entries to fetch, as --list shows them")
    p.add_argument("--all", action="store_true", help="fetch every entry")
    p.add_argument("--list", action="store_true", help="show the entries with their sizes and sources, and fetch nothing")
    a = p.parse_args(argv)
    if a.list:
        for e in ENTRIES:
            print(f"{e['name']:<20}{size_of(e):<28}{e['url']} {e.get('member') or e.get('prefix') or ''} -> {e['dest']}")
        return 0
    unknown = [n for n in a.names if n not in {e["name"] for e in ENTRIES}]
    wrong = (f"there is no entry {', '.join(unknown)}; python tools/fetch_data.py --list shows the names" if unknown
             else "give names or --all, not both" if a.names and a.all
             else "name what to fetch (python tools/fetch_data.py --list shows the names), or pass --all" if not (a.names or a.all)
             else "set SLAM_EXTRA to the folder the data should go to, for example export SLAM_EXTRA=$HOME/slam-data" if not os.environ.get("SLAM_EXTRA")
             else None)
    if wrong:
        print(f"fetch_data: {wrong}.", file=sys.stderr)
        return 2
    extra = Path(os.environ["SLAM_EXTRA"])
    chosen = [e for e in ENTRIES if a.all or e["name"] in a.names]
    print(f"to fetch into {extra.resolve()} (what is there already is checked, not fetched again):")
    for e in chosen:
        print(f"  {e['name']:<20}{size_of(e):<28}-> {e['dest']}")
    sys.stdout.flush()
    for e in chosen:
        fetch(e, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
