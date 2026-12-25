"""
Self-test for build_era5_climatology.py's resumable run. numpy only, no network:

    python3 scripts/provenance/test_build_era5_climatology.py

A small synthetic stand-in for the ARCO-ERA5 store (same variables, same 37 levels, the
same xarray `.isel(...).values` access) drives the real `main()`. What it pins:

  1. Accumulator.merge reproduces a single-pass covariance (vs np.cov) when the parts
     were accumulated about DIFFERENT shifts.
  2. A run split into segments, interrupted mid-segment and mid-holdout, and resumed
     writes tables byte-identical to an uninterrupted run.
  3. The segmented result matches an unsegmented (--segments 1) run to rounding.
  4. Changing a training setting on an existing state directory is refused; changing
     only the holdout settings is allowed.
  5. A transient read failure is retried, not fatal.
  6. --status works offline, and --segment runs only what it names.
  7. The effective-sample guard skips thin elevated classes, removes their stale
     tables, and refuses a thin LOW class outright.
  8. --export-holdout, interrupted and resumed, saves moments from which the holdout
     pass's own scores are recovered, and leaves the tables alone.
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_era5_climatology as gen  # noqa: E402

ERA5_LEVELS = np.array([1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225,
                        250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 775, 800,
                        825, 850, 875, 900, 925, 950, 975, 1000], dtype=np.float64)


class _Var:
    def __init__(self, data, store):
        self.data, self.store = data, store

    def isel(self, time, latitude, longitude):
        self.store.on_read(time)
        a = self.data[time]
        a = a[..., latitude, longitude] if a.ndim == 3 else a[latitude, longitude]
        return _Values(a)


class _Values:
    def __init__(self, a):
        self.values = a


class _Coord:
    def __init__(self, a):
        self.values = a


class FakeStore:
    """Synthetic ERA5: train 2001-2002, holdout 2003, 2 timesteps/month, plus decoys."""

    def __init__(self, n_lat=13, n_lon=180, seed=0):
        rng = np.random.default_rng(seed)
        times = []
        for y in (2001, 2002, 2003):
            for m in range(1, 13):
                times += [f"{y}-{m:02d}-01T12", f"{y}-{m:02d}-15T00", f"{y}-{m:02d}-07T06"]
        self.time = _Coord(np.array(times, dtype="datetime64[h]").astype("datetime64[ns]"))
        self.level = _Coord(ERA5_LEVELS.copy())               # ascending, like ERA5
        self.latitude = _Coord(np.linspace(90, -90, n_lat))  # descending, like ERA5
        nt, nl = len(times), len(ERA5_LEVELS)
        p = ERA5_LEVELS[None, :, None, None]
        common = rng.standard_normal((nt, 1, n_lat, n_lon))  # cross-level correlation
        T = 220 + 70 * (p / 1000) ** 0.3 + 3 * common + rng.standard_normal((nt, nl, n_lat, n_lon))
        q = 0.015 * (p / 1000) ** 3 * np.exp(0.3 * common + 0.2 * rng.standard_normal(T.shape))
        o3 = 5e-6 * np.exp(-((np.log(p) - np.log(10)) ** 2) / 4) * np.exp(
            0.1 * rng.standard_normal(T.shape))
        u = rng.random((nt, n_lat, n_lon))
        sp = np.where(u < 0.8, 960 + 50 * rng.random(u.shape),
                      np.where(u < 0.95, 820 + 100 * rng.random(u.shape),
                               550 + 200 * rng.random(u.shape))) * 100.0     # Pa
        ts = T[:, -1] + rng.standard_normal(u.shape)
        f32 = lambda a: a.astype(np.float32)
        self.temperature = _Var(f32(T), self)
        self.specific_humidity = _Var(f32(q), self)
        self.ozone_mass_mixing_ratio = _Var(f32(o3), self)
        self.skin_temperature = _Var(f32(ts), self)
        self.surface_pressure = _Var(f32(sp), self)
        self.reads = 0
        self.interrupt_after = None   # raise KeyboardInterrupt on the Nth variable read
        self.fail_once_at = None      # raise OSError once on the Nth variable read

    def on_read(self, ti):
        self.reads += 1
        if self.fail_once_at is not None and self.reads == self.fail_once_at:
            self.fail_once_at = None
            raise OSError("synthetic network blip")
        if self.interrupt_after is not None and self.reads >= self.interrupt_after:
            self.interrupt_after = None
            raise KeyboardInterrupt


BASE = ["--years", "2001", "2002", "--holdout-years", "2003", "2003",
        "--lat-stride", "1", "--lon-stride", "1", "--segments", "4"]


def run(ds, state, out, *extra):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = gen.main(BASE + ["--state-dir", state, "--out", out, *extra], ds=ds,
                      sleep=lambda s: None)
    return rc, buf.getvalue()


def tables(out):
    return {f: open(os.path.join(out, f), "rb").read() for f in sorted(os.listdir(out))}


def test_merge(tmp):
    rng = np.random.default_rng(1)
    X = (rng.standard_normal((900, 5)) @ rng.standard_normal((5, 5))
         + np.array([-12.7, 250.0, 3.0, -18.0, 0.5])).astype(np.float32)
    h = np.zeros((900, 2))
    whole, merged = gen.Accumulator(5, 2), gen.Accumulator(5, 2)
    whole.add(X, h, h)
    for part in (X[:100], X[100:550], X[550:]):     # each part picks its own shift
        a = gen.Accumulator(5, 2)
        a.add(part, h[: len(part)], h[: len(part)])
        merged.merge(a)
    merged.merge(gen.Accumulator(5, 2))             # merging an empty one is a no-op
    ref = np.cov(X.astype(np.float64), rowvar=False)
    for acc in (whole, merged):
        mean, sd, corr, _, _ = acc.finish()
        cov = corr * np.outer(sd, sd)
        assert np.allclose(cov, ref, rtol=1e-11, atol=0), np.abs(cov - ref).max()
        assert np.allclose(mean, X.astype(np.float64).mean(0), rtol=1e-12)
    # serialization round trip is exact
    z = merged.to_arrays("r")
    back = gen.Accumulator.from_arrays(z, "r", 5, 2)
    assert back.n == merged.n and np.array_equal(back.s2, merged.s2)
    print("  ok  merge across different shifts matches np.cov; round trip exact")


def test_resume(tmp):
    ds = FakeStore()
    sA, oA = os.path.join(tmp, "stateA"), os.path.join(tmp, "outA")
    rc, log = run(ds, sA, oA)
    assert rc == 0, log
    ref = tables(oA)
    assert len(ref) >= 24, sorted(ref)
    n_reads_straight = ds.reads

    # Same thing, but: one segment on its own, a Ctrl-C mid-segment, a Ctrl-C mid-holdout,
    # a network blip, and segments run out of order.
    ds = FakeStore()
    sB, oB = os.path.join(tmp, "stateB"), os.path.join(tmp, "outB")
    rc, log = run(ds, sB, oB, "--segment", "3")
    assert rc == 0 and not os.path.exists(oB), log
    assert "segment  3:" in log and " 12/ 12  complete" in log, log
    ds.interrupt_after = ds.reads + 5 * 4 + 2       # inside the 5th timestep of seg 1
    rc, log = run(ds, sB, oB)
    assert rc == 130 and "interrupted" in log, log
    assert gen._segment_done_count(sB, 1) == 4, gen._segment_done_count(sB, 1)
    assert gen._segment_done_count(sB, 2) == 0
    rc, log = run(ds, sB, oB, "--segment", "4", "2")
    assert rc == 0, log
    reads_before = ds.reads
    ds.fail_once_at = ds.reads + 3                  # transient error, retried
    # segment 1 has 12 - 4 = 8 timesteps left; then stop inside the 4th holdout read
    # (the blip costs 3 variable reads: two that succeeded, then the one that failed)
    ds.interrupt_after = ds.reads + 3 + 8 * 5 + 3 * 5 + 1
    rc, log = run(ds, sB, oB)
    assert rc == 130 and "retry 1/" in log, log
    with np.load(os.path.join(sB, "holdout.npz")) as z:
        assert len(z["done"]) == 3, len(z["done"])      # stopped inside holdout read 4
    rc, log = run(ds, sB, oB)
    assert rc == 0, log
    got = tables(oB)
    assert got.keys() == ref.keys()
    for f in ref:
        assert got[f] == ref[f], f"{f} differs after interrupted/resumed run"
    # A fully complete state reruns without reading anything.
    r0 = ds.reads
    rc, log = run(ds, sB, oB)
    assert rc == 0 and ds.reads == r0, (ds.reads - r0, log)
    print(f"  ok  interrupted+resumed run byte-identical to straight run "
          f"({len(ref)} tables, {n_reads_straight // 5} reads straight)")


def test_unsegmented_equivalence(tmp):
    ds = FakeStore()
    s4, o4 = os.path.join(tmp, "s4"), os.path.join(tmp, "o4")
    s1, o1 = os.path.join(tmp, "s1"), os.path.join(tmp, "o1")
    assert run(ds, s4, o4)[0] == 0
    buf = io.StringIO()
    args = list(BASE)
    args[args.index("--segments") + 1] = "1"
    with contextlib.redirect_stdout(buf):
        assert gen.main(args + ["--state-dir", s1, "--out", o1], ds=ds,
                        sleep=lambda s: None) == 0
    a, b = tables(o4), tables(o1)
    assert a.keys() == b.keys()
    worst = 0
    for f in a:
        la = [l for l in a[f].decode().splitlines() if not l.startswith("#")]
        lb = [l for l in b[f].decode().splitlines() if not l.startswith("#")]
        assert len(la) == len(lb)
        for x, y in zip(la, lb):
            try:
                va = np.array([float(t) for t in x.split(",")])
                vb = np.array([float(t) for t in y.split(",")])
            except ValueError:
                assert x == y
                continue
            # correlations are integers at 1e6; allow one count of rounding
            worst = max(worst, np.abs(va - vb).max())
    assert worst <= 1.0, worst
    print(f"  ok  segmented run equals unsegmented to rounding "
          f"(max table diff {worst:g} in last printed digit)")


def test_config_guard(tmp):
    ds = FakeStore()
    s, o = os.path.join(tmp, "sg"), os.path.join(tmp, "og")
    assert run(ds, s, o, "--segment", "1")[0] == 0
    try:
        run(ds, s, o, "--segment", "2", "--lon-stride", "2")
    except SystemExit as e:
        assert "different settings" in str(e) and "lon_stride" in str(e), e
    else:
        raise AssertionError("changed lon-stride was accepted on an existing state dir")
    rc, log = run(ds, s, o, "--segment", "2", "--skip-holdout")
    assert rc == 0, log
    print("  ok  training-setting change refused; holdout-only change allowed")


def test_status_offline(tmp):
    ds = FakeStore()
    s, o = os.path.join(tmp, "ss"), os.path.join(tmp, "os")
    assert run(ds, s, o, "--segment", "2")[0] == 0
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert gen.main(["--status", "--state-dir", s]) == 0     # ds=None, no xarray
    out = buf.getvalue()
    assert "segment  2:  12/ 12  complete" in out and "not started" in out, out
    assert "holdout   :   0/ 24" in out, out
    print("  ok  --status reads progress offline")


def test_eff_guard(tmp):
    ds = FakeStore()
    s, o = os.path.join(tmp, "se"), os.path.join(tmp, "oe")
    assert run(ds, s, o)[0] == 0
    full = set(tables(o))
    assert any(f.endswith("_high.csv") for f in full)
    stale = os.path.join(o, "era5_clim_b4_jja_mid.csv")
    assert os.path.exists(stale)
    # The fake store has ~18 high and ~54 mid columns per band per timestep against ~288
    # low, so a threshold of 100 must drop every elevated table and keep every low one.
    old = gen.MIN_EFF_COLUMNS
    gen.MIN_EFF_COLUMNS = 100
    try:
        rc, log = run(ds, s, o)
        assert rc == 0, log
        left = set(tables(o))
        assert left and all(f.endswith("_low.csv") for f in left), sorted(left)
        assert not os.path.exists(stale) and "removed stale" in log, log
        assert "too few independent columns" in log
        gen.MIN_EFF_COLUMNS = 10 ** 6            # now even the low class is too thin
        try:
            run(ds, s, o)
        except RuntimeError as e:
            assert "_low" in str(e) and "sampling failure" in str(e), e
        else:
            raise AssertionError("a thin LOW class was not refused")
    finally:
        gen.MIN_EFF_COLUMNS = old
    print(f"  ok  effective-sample guard: {len(full) - len(left)} thin elevated tables "
          "skipped + stale files removed; thin low class refused")


def test_export_holdout(tmp):
    ds = FakeStore()
    s, o = os.path.join(tmp, "sx"), os.path.join(tmp, "ox")
    assert run(ds, s, o)[0] == 0
    before = tables(o)
    ds.interrupt_after = ds.reads + 7 * 5 + 2       # inside the 8th export read
    rc, log = run(ds, s, o, "--export-holdout")
    assert rc == 130, log
    assert len(os.listdir(os.path.join(s, "holdout_moments"))) == 7
    r0 = ds.reads
    rc, log = run(ds, s, o, "--export-holdout")
    assert rc == 0 and ds.reads - r0 == (24 - 7) * 5, (ds.reads - r0, log)
    assert tables(o) == before
    r0 = ds.reads
    assert run(ds, s, o, "--export-holdout")[0] == 0 and ds.reads == r0

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert gen.main(["--status", "--state-dir", s]) == 0
    assert "moments   :  24/ 24" in buf.getvalue(), buf.getvalue()

    # Rebuild each prior from the training segments, then d2 from the moments alone.
    train = {}
    for k in range(1, 5):
        with np.load(gen._segment_path(s, k)) as z:
            for name in {f.split("/")[0] for f in z.files if f.endswith("/s2")}:
                dim = z[f"{name}/s2"].shape[0]
                a = gen.Accumulator.from_arrays(z, name, dim, (dim - 1) // 3)
                train[name].merge(a) if name in train else train.update({name: a})
    with np.load(gen._holdout_path(s)) as z:
        ref = {name: (int(z[f"{name}/n"]), float(z[f"{name}/d2"]), float(z[f"{name}/d2_par"]))
               for name in {f.split("/")[0] for f in z.files if f.endswith("/d2")}}
        h_idx = [int(t) for t in z["h_idx"]]
    moments = gen.load_holdout_moments(s, h_idx)
    assert ref
    for name, (n, d2, d2_par) in ref.items():
        mean, sd, corr, _, _ = train[name].finish()
        n_lev = (len(mean) - 1) // 3
        levels = np.sort(ERA5_LEVELS)[::-1][-n_lev:]
        M = np.zeros((len(mean), len(mean)))
        for a in moments[name]:                     # scatter about the TRAINING mean
            d = a.shift - mean
            M += a.s2 + np.outer(a.s1, d) + np.outer(d, a.s1) + a.n * np.outer(d, d)
        assert sum(a.n for a in moments[name]) == n
        for Sa, want in ((corr * np.outer(sd, sd), d2), (gen.matern_prior(levels), d2_par)):
            got = np.trace(np.linalg.solve(Sa, M))
            assert abs(got / want - 1) < 1e-6, (name, got, want)
    print(f"  ok  exported moments reproduce the holdout d2 of both priors in "
          f"{len(ref)} regimes")


def main():
    tmp = tempfile.mkdtemp(prefix="era5clim_test_")
    try:
        for t in (test_merge, test_resume, test_unsegmented_equivalence,
                  test_config_guard, test_status_offline, test_eff_guard,
                  test_export_holdout):
            t(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("all passed")


if __name__ == "__main__":
    main()
