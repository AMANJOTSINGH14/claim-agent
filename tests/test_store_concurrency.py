"""Regression (2026-11-19): a status poll reading sweep.json while it was being replaced raised
PermissionError on Windows and returned HTTP 500. Label: unit."""
import threading

from app import store


def test_concurrent_reads_and_writes_do_not_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    state, _ = store.new_sweep("fixture", "pytest")
    errors = []

    def writer():
        for i in range(200):
            s = store.load(state["id"]); s["events"].append({"i": i}); store.save(s)

    def reader():
        for _ in range(400):
            try:
                store.load(state["id"])
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

    threads = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(4)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert errors == []
    assert len(store.load(state["id"])["events"]) == 200


def test_stage_files_are_never_seen_half_written(tmp_path):
    """Practice run 7: a rebuild read a result file another thread was still writing, crashed, and left two photos
    "reading" forever. Writers replace the file atomically; readers treat a damaged file as missing."""
    import threading
    path = tmp_path / "stages" / "card" / "fr-0001.json"
    big = {"corners_px": [[i, i] for i in range(4000)], "H": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    bad, stop = [], threading.Event()

    def reader():
        while not stop.is_set():
            got = store.read_json(path)
            if got is not None and len(got.get("corners_px", [])) != 4000:
                bad.append(got)
    t = threading.Thread(target=reader)
    t.start()
    for _ in range(60):
        store.write_json(path, big)
    stop.set(); t.join()
    assert not bad and store.read_json(path)["H"]
    path.write_text('{"corners_px": [[1, 1], [2', encoding="utf-8")          # a damaged file
    assert store.read_json(path) is None and store.read_json(path, {}) == {}
    assert not list(path.parent.glob("*.tmp"))
