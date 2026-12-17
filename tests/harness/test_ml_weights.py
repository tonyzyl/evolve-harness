"""Retention protects live stages and the final winner even when validation rankings change."""

from concurrent.futures import ThreadPoolExecutor
import json

from evolve_harness.ml.weights import WeightStore
from evolve_harness.storage.records import sha256


def test_concurrent_top_k_pin_and_orphan_recovery(tmp_path):
    store = WeightStore(tmp_path / "fit_weights", k=1)
    receipts = tmp_path / "scores"
    receipts.mkdir()

    def finish(source, score, *, final=False):
        with store.stage() as stage:
            path = stage / "seed.f32"
            path.write_bytes(source.encode())
            h = sha256(path)
            (receipts / source).write_text(str(score))
            store.commit(source, [(path, {"weights_sha256": h, "seed": 42})], score, final=final)
            return h

    with store.stage() as live:
        (live / "active").write_text("in progress")
        with ThreadPoolExecutor(max_workers=2) as pool:
            low, high = list(pool.map(finish, ("low", "high"), (0.2, 0.8)))
        assert (live / "active").exists()
        assert not (store.objects / (low + ".f32")).exists()
        assert (store.objects / (high + ".f32")).exists()
    winner = finish("finalist", 0.9, final=True)
    pinned = store.select("finalist")
    assert pinned["weights_sha256"] == winner and sha256(pinned["file"]) == winner
    # Simulate a crash after index publication but before displaced data was reclaimed.
    (store.objects / (low + ".f32")).write_bytes(b"orphan")
    stale = store.stage_root / "trial-interrupted"
    stale.mkdir()
    (stale / "lease").touch()
    with WeightStore(store.root, 1).stage():
        assert not stale.exists() and not (store.objects / (low + ".f32")).exists()
        assert {p.stem for p in store.objects.glob("*.f32")} == {winner, high}
    assert (
        json.loads((store.root / "index.json").read_text())["winner"]["source_sha256"] == "finalist"
    )
    assert sorted(p.name for p in receipts.iterdir()) == ["finalist", "high", "low"]
