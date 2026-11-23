"""summits.py: mapped summits put back on the elevation tiles where the radar model lost a spire (El Chalten)."""
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import summits as s  # noqa: E402

# Monte Fitz Roy (OSM), and the z15 tile it stands on
FITZ = (-49.2712, -73.0432)


def tile_of(lat, lon, z):
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    la = math.radians(lat)
    y = int((1 - math.asinh(math.tan(la)) / math.pi) / 2 * n)
    return x, y


def at(a, z, x, y, lat, lon):
    """a's value at the pixel holding (lat, lon)."""
    lons, lats = s.pixel_lonlat(z, x, y, a.shape[0])
    return float(a[int(np.argmin(np.abs(lats - lat))), int(np.argmin(np.abs(lons - lon)))])


class Feats:
    def __init__(self, rows):
        self.attrs = {"cy": np.array([r[0] for r in rows], float), "cx": np.array([r[1] for r in rows], float),
                      "elevation": np.array([r[2] for r in rows], float), "name": [r[3] for r in rows]}


class FakeReader:
    def __init__(self, rows):
        self.rows, self.queries = rows, 0

    def query(self, layer, cell):
        assert layer == s.LAYER
        self.queries += 1
        return Feats(self.rows), {}


class FakeDem:
    """gate_tile: ridges `relief` m high every few pixels, so every 1 km has that relief (or None: unavailable)."""
    def __init__(self, relief=2000.0, base=1500.0, missing=False):
        self.relief, self.base, self.missing, self.gates = relief, base, missing, 0

    def gate_tile(self, z, x, y):
        self.gates += 1
        if self.missing:
            return None
        ridges = (np.arange(512) % 4 == 0).astype(np.float32)[None, :] * np.ones((512, 1), np.float32)
        return self.base + self.relief * ridges


def provider(d, rows):
    r = FakeReader(rows)
    return s.Provider(d, None, release="test", reader=lambda: r), r


class RaiseTest(unittest.TestCase):
    def test_a_spire_rises_to_its_height(self):
        z = 15
        x, y = tile_of(*FITZ, z)
        a = np.full((512, 512), 2800.0, np.float32)
        out = s.raise_to(a, z, x, y, [(FITZ[0], FITZ[1], 3405.0, 900.0, "Fitz Roy")])
        self.assertAlmostEqual(at(out, z, x, y, *FITZ), 3405.0, delta=s.SLOPE * 2.0)     # (a 1.6 m pixel)
        self.assertEqual(out.max(), out.max())
        self.assertLessEqual(float(out.max()), 3405.0 + 1e-3)
        # the cone meets the ground (3405 - 2800) / SLOPE = 242 m out; beyond it nothing changed
        lons, lats = s.pixel_lonlat(z, x, y)
        mx = s.M_PER_DEG * math.cos(math.radians(FITZ[0]))
        d = np.hypot((lons[None, :] - FITZ[1]) * mx, (lats[:, None] - FITZ[0]) * s.M_PER_DEG)
        np.testing.assert_array_equal(out[d > 250.0], a[d > 250.0])
        self.assertTrue((out >= a).all())

    def test_ground_above_the_cone_is_kept(self):
        """Where the model already reaches the summit (a broad mountain), nothing changes."""
        z = 15
        x, y = tile_of(*FITZ, z)
        a = np.full((512, 512), 3500.0, np.float32)
        out = s.raise_to(a, z, x, y, [(FITZ[0], FITZ[1], 3405.0, 900.0, "")])
        np.testing.assert_array_equal(out, a)

    def test_the_raise_is_capped(self):
        z = 15
        x, y = tile_of(*FITZ, z)
        a = np.full((512, 512), 1000.0, np.float32)
        out = s.raise_to(a, z, x, y, [(FITZ[0], FITZ[1], 3405.0, 400.0, "")])
        self.assertAlmostEqual(float(out.max()), 1400.0, places=3)

    def test_a_summit_far_away_leaves_the_tile(self):
        z = 15
        x, y = tile_of(*FITZ, z)
        a = np.full((512, 512), 100.0, np.float32)
        self.assertIs(s.raise_to(a, z, x, y, [(FITZ[0] + 0.1, FITZ[1], 3405.0, 900.0, "")]), a)

    def test_neighbour_tiles_agree_at_their_edge(self):
        """The cone is a function of position only: two tiles side by side meet without a step."""
        z = 16
        x, y = tile_of(*FITZ, z)
        a = np.full((512, 512), 2900.0, np.float32)
        # a summit right on the edge between x and x + 1
        lon_edge = (x + 1) / 2 ** z * 360.0 - 180.0
        pk = [(FITZ[0], lon_edge, 3300.0, 900.0, "")]
        left, right = s.raise_to(a, z, x, y, pk), s.raise_to(a, z, x + 1, y, pk)
        self.assertLess(float(np.abs(left[:, -1] - right[:, 0]).max()), s.SLOPE * 0.8 + 1e-3)   # (one 0.4 m pixel)
        self.assertGreater(float(left[:, -1].max()), 3250.0)

    def test_coarse_tiles_keep_the_summit_for_a_coarse_grid(self):
        """Dilated on a z10 tile: every point within DILATE_PX pixels holds the full height."""
        z = 10
        x, y = tile_of(*FITZ, z)
        a = np.full((512, 512), 2600.0, np.float32)     # (within the 900 m cap of 3405)
        px = s.pixel_m(z, FITZ[0])
        out = s.raise_to(a, z, x, y, [(FITZ[0], FITZ[1], 3405.0, 900.0, "")], s.DILATE_PX * px)
        lons, lats = s.pixel_lonlat(z, x, y)
        mx = s.M_PER_DEG * math.cos(math.radians(FITZ[0]))
        d = np.hypot((lons[None, :] - FITZ[1]) * mx, (lats[:, None] - FITZ[0]) * s.M_PER_DEG)
        np.testing.assert_allclose(out[d <= s.DILATE_PX * px], 3405.0)


class GateTest(unittest.TestCase):
    def test_flat_country_and_bad_heights_are_left_out(self):
        peaks = [(1.0, 2.0, 3405.0, "steep"), (2.0, 2.0, 900.0, "gentle"), (3.0, 2.0, float("nan"), "no ele"),
                 (4.0, 2.0, 12000.0, "typo")]
        relief = {1.0: 1300.0, 2.0: 120.0, 3.0: 2000.0, 4.0: 2000.0}
        got = s.gate(peaks, lambda la, lo: relief[la])
        self.assertEqual([g[4] for g in got], ["steep"])
        self.assertEqual(got[0][3], 900.0)          # (capped at MAX_RAISE_M)

    def test_cap_is_the_relief(self):
        got = s.gate([(1.0, 2.0, 2000.0, "a")], lambda la, lo: 450.0)
        self.assertEqual(got[0][3], 450.0)


class ProviderTest(unittest.TestCase):
    def test_region_read_once_then_from_disk(self):
        with tempfile.TemporaryDirectory() as d:
            p, r = provider(d, [(FITZ[0], FITZ[1], 3405.0, "Monte Fitz Roy")])
            dem = FakeDem()
            z = 15
            x, y = tile_of(*FITZ, z)
            a = np.full((512, 512), 2800.0, np.float32)
            out, complete = p.apply(dem, (z, x, y), a)
            self.assertTrue(complete)
            self.assertGreater(float(out.max()), 3350.0)
            self.assertEqual(r.queries, 1)
            p.apply(dem, (z, x, y), a)
            self.assertEqual(r.queries, 1)          # (memory)
            p2, r2 = provider(d, [])
            out2, _ = p2.apply(dem, (z, x, y), a)
            self.assertEqual(r2.queries, 0)         # (disk)
            np.testing.assert_array_equal(out2, out)
            rx, ry = tile_of(*FITZ, s.GATE_ZOOM)
            with open(p._path(rx, ry), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["summits"][0][4], "Monte Fitz Roy")

    def test_flat_region_asks_no_summits(self):
        with tempfile.TemporaryDirectory() as d:
            p, r = provider(d, [(FITZ[0], FITZ[1], 3405.0, "")])
            z = 15
            x, y = tile_of(*FITZ, z)
            a = np.full((512, 512), 10.0, np.float32)
            out, complete = p.apply(FakeDem(relief=50.0), (z, x, y), a)
            self.assertTrue(complete)
            self.assertIs(out, a)
            self.assertEqual(r.queries, 0)

    def test_unavailable_is_incomplete_and_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            p, r = provider(d, [(FITZ[0], FITZ[1], 3405.0, "")])
            z = 15
            x, y = tile_of(*FITZ, z)
            a = np.full((512, 512), 2800.0, np.float32)
            dem = FakeDem(missing=True)
            out, complete = p.apply(dem, (z, x, y), a)
            self.assertFalse(complete)
            self.assertIs(out, a)
            n = dem.gates
            p.apply(dem, (z, x, y), a)
            self.assertEqual(dem.gates, n)          # (not asked again before RETRY_S)
            self.assertFalse(os.path.exists(p._path(*tile_of(*FITZ, s.GATE_ZOOM))))

    def test_coarse_tiles_are_left_alone(self):
        with tempfile.TemporaryDirectory() as d:
            p, r = provider(d, [(FITZ[0], FITZ[1], 3405.0, "")])
            a = np.zeros((512, 512), np.float32)
            x, y = tile_of(*FITZ, s.MIN_ZOOM - 1)
            self.assertEqual(p.apply(FakeDem(), (s.MIN_ZOOM - 1, x, y), a), (a, True))

    def test_off_switch(self):
        self.assertFalse(s.enabled({"BNE_SUMMITS": "off"}))
        self.assertTrue(s.enabled({}))


if __name__ == "__main__":
    unittest.main()
