"""roads.right_of_way: a town street's mapped width wider than any carriageway of its class is its right of way
(Acassuso, Buenos Aires: width=15 drawn as 15 m of asphalt over the front of the houses)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roads  # noqa: E402
import roadwidth  # noqa: E402

nan = np.nan


class RightOfWayTest(unittest.TestCase):
    def run_cols(self, cls, lanes, width):
        rule = np.array(width, np.float64)
        osm = np.array(width, np.float64)
        roads.right_of_way(cls, np.array(lanes, np.float64), rule, osm)
        return rule, osm

    def test_a_town_street_of_15_m_is_9_m_of_carriageway(self):
        rule, osm = self.run_cols(["residential"], [nan], [15.0])
        self.assertAlmostEqual(rule[0], 9.0)
        self.assertAlmostEqual(osm[0], 9.0)
        self.assertEqual(roadwidth.split(15.0), (9.0, 3.0))

    def test_one_lane_in_15_m_is_a_right_of_way_too(self):
        """Cuyo: lanes=1, width=15; four lanes in 15 m are a carriageway."""
        rule, osm = self.run_cols(["residential", "residential"], [1.0, 4.0], [15.0, 15.0])
        self.assertEqual(list(osm), [9.0, 15.0])

    def test_left_as_mapped(self):
        """Within a carriageway's reach, with a mapped lane count, on a bigger road, or without a width."""
        cls = ["residential", "residential", "primary", "living_street", "unclassified"]
        lanes = [nan, 4.0, nan, nan, nan]
        width = [9.5, 15.0, 15.0, nan, ROW]
        rule, osm = self.run_cols(cls, lanes, width)
        np.testing.assert_array_equal(rule, np.array(width))
        np.testing.assert_array_equal(osm, np.array(width))


ROW = roads.ROW_MIN_M
DEG = 1.0 / 111320.0        # ~1 m of longitude near the equator


def street(pieces):
    """Features of road pieces [(name, (x0, x1) m along y = 0, osm width or nan, oneway)] (lon = x m)."""
    import mapgeom as mg
    geoms = [(mg.LINE, [[np.array([[x0 * DEG, 0.0], [x1 * DEG, 0.0]])]]) for _, (x0, x1), _, _ in pieces]
    f = mg.build("roads", mg.text_column([f"r{k:03d}" for k in range(len(pieces))]), geoms)
    f.attrs["name"] = mg.text_column([p[0] for p in pieces])
    f.attrs["osm_oneway"] = mg.text_column(["yes" if p[3] else "" for p in pieces])
    return f, np.array([p[2] for p in pieces], np.float64)


class ContinueWidthsTest(unittest.TestCase):
    def fill(self, pieces):
        f, w = street(pieces)
        roads.continue_widths(f, ["residential"] * len(pieces), w)
        return [None if np.isnan(v) else v for v in w]

    def test_unmapped_blocks_take_the_street_s_width(self):
        """Intendente Alfaro: mapped 10 m, two blocks unmapped (drawn 7.7 m) beside them."""
        got = self.fill([("Alfaro", (0, 100), 10.0, True), ("Alfaro", (100, 200), nan, True),
                         ("Alfaro", (200, 300), nan, True), ("Alfaro", (300, 400), 10.0, True)])
        self.assertEqual(got, [10.0, 10.0, 10.0, 10.0])

    def test_the_narrower_of_both_ways(self):
        got = self.fill([("A", (0, 100), 12.0, False), ("A", (100, 200), nan, False), ("A", (200, 300), 8.0, False)])
        self.assertEqual(got[1], 8.0)

    def test_across_a_short_jog_not_a_long_gap(self):
        """A 50 m jog along another street is crossed; a 100 m gap is not."""
        got = self.fill([("A", (0, 100), 10.0, True), ("B", (100, 150), nan, True), ("A", (150, 250), nan, True)])
        self.assertEqual(got, [10.0, None, 10.0])
        got = self.fill([("A", (0, 100), 10.0, True), ("A", (200, 300), nan, True)])
        self.assertEqual(got, [10.0, None])

    def test_other_streets_one_way_sense_and_distance(self):
        got = self.fill([("A", (0, 100), 10.0, True), ("B", (100, 200), nan, True)])
        self.assertEqual(got[1], None)                  # (another name)
        got = self.fill([("A", (0, 100), 10.0, True), ("A", (100, 200), nan, False)])
        self.assertEqual(got[1], None)                  # (two-way: another carriageway)
        far = [("A", (0, 100), 10.0, True)] + [("A", (100 + 100 * k, 200 + 100 * k), nan, True) for k in range(5)]
        got = self.fill(far)
        self.assertEqual(got[1:4], [10.0, 10.0, 10.0])  # (within CONTINUE_M of it ...)
        self.assertEqual(got[5], None)                  # (... not past it)

    def test_a_fork_stops_it(self):
        got = self.fill([("A", (0, 100), 10.0, True), ("A", (100, 200), nan, True), ("A", (100, 180), nan, True)])
        self.assertEqual(got[1:], [None, None])

if __name__ == "__main__":
    unittest.main()
