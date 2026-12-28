"""tools/fetch_data.py fetches only what it is told to, into a folder it was given. No test here reaches the network: the two calls of
urllib through which it opens one are replaced."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("fetch_data", Path(__file__).resolve().parents[1] / "tools" / "fetch_data.py")
fd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fd)


@pytest.fixture(autouse=True)
def opened(monkeypatch):
    """The URLs that were asked for. Each request fails here."""
    asked = []

    def refuse(url, *a, **k):
        asked.append(getattr(url, "full_url", url))
        raise AssertionError("a test reached for the network")
    monkeypatch.setattr(fd.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(fd.urllib.request, "urlretrieve", refuse)
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    return asked


def run(argv, capsys):
    try:
        code = fd.main(argv)
    except SystemExit as e:
        code = e.code
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize("argv, extra, says", [
    ([], True, "--all"),
    (["V2_01_esay"], True, "--list"),
    (["kitti_calib", "nothing"], True, "nothing"),
    (["kitti_calib", "--all"], True, "--all"),
    (["kitti_calib"], False, "SLAM_EXTRA"),
    (["--all"], False, "SLAM_EXTRA"),
    (["kitti_calib"], "", "SLAM_EXTRA"),                  # an empty value would be the current folder
])
def test_a_call_that_is_not_clear_fetches_nothing(argv, extra, says, opened, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    if extra is False:
        monkeypatch.delenv("SLAM_EXTRA", raising=False)
    else:
        monkeypatch.setenv("SLAM_EXTRA", str(tmp_path) if extra else "")
    code, _, err = run(argv, capsys)
    assert code == 2 and not opened and not list(tmp_path.iterdir())
    assert says in err and err.count("\n") == 1 and err.endswith(".\n")


def test_help_and_list_need_no_folder_and_fetch_nothing(opened, capsys, monkeypatch):
    monkeypatch.delenv("SLAM_EXTRA", raising=False)
    code, out, _ = run(["--help"], capsys)
    assert code == 0 and "--all" in out and "--list" in out and "SLAM_EXTRA" in out
    code, out, _ = run(["--list"], capsys)
    lines = {l.split()[0]: l for l in out.splitlines()}
    assert code == 0 and not opened and set(lines) == {e["name"] for e in fd.ENTRIES}
    assert "1.3 MB" in lines["kitti_poses"] and "of the 6.0 GB archive" in lines["V2_01_easy"] and "size not recorded" in lines["tum_walking_rpy"]


@pytest.mark.parametrize("argv, names", [(["--all"], [e["name"] for e in fd.ENTRIES]), (["kitti_poses", "V1_01_easy"], ["V1_01_easy", "kitti_poses"])])
def test_what_is_named_is_said_first_and_then_fetched(argv, names, opened, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("SLAM_EXTRA", str(tmp_path))
    said = []
    monkeypatch.setattr(fd, "fetch", lambda e, extra: said.append((e["name"], extra, capsys.readouterr().out)))
    assert run(argv, capsys)[0] == 0 and [n for n, *_ in said] == names
    first = said[0][2]
    assert str(tmp_path) in first and all(n in first for n in names)
