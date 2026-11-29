"""vrdistance.py: the VR draw distance, patched in a game's memory (here a fake game over a synthetic executable)."""
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vrdistance as v  # noqa: E402

BASE = 0x140000000
SLOT = 0x150000000


class FakeGame:
    """A game process over the synthetic image: memory as a bytearray, a slot page, every pause counted."""

    def __init__(self, image, function_at, modules=("beamng.drive.x64.exe",), pid=42, created=7):
        self.image, self.function_at = image, function_at
        self.mem = bytearray(image.buf)
        self.base, self.pid, self.created, self.exe = BASE, pid, created, "BeamNG.drive.x64.exe"
        self.modules = list(modules)
        self.slot = None
        self.pauses, self.freed, self.paused = 0, [], False

    def load_image(self):
        return v.Image(bytearray(self.mem), self.image.code, self.image.data), self.function_at, 0x1234

    def read(self, address, size):
        at = address - self.base
        return bytes(self.mem[at:at + size])

    def write_code(self, address, data):
        assert self.paused, "code written while the game runs"
        at = address - self.base
        self.mem[at:at + len(data)] = data
        return True

    def allocate_near(self, image_end):
        self.slot = bytearray(16)
        return SLOT

    def write_slot(self, slot, distance):
        self.slot[:] = struct.pack("<f", distance) + b"\0" * 4 + struct.pack("<d", distance)
        return True

    def free(self, address):
        self.freed.append(address)

    def suspended(self):
        game = self

        class S:
            def __enter__(self):
                game.pauses += 1
                game.paused = True

            def __exit__(self, *exc):
                game.paused = False
        return S()

    # what the game reads now
    def float_imm(self):
        return struct.unpack_from("<f", self.mem, 0x2044)[0]

    def const_target(self, rva):
        return BASE + rva + 4 + struct.unpack_from("<i", self.mem, rva)[0]


def game():
    image, function_at = v.synthetic_image()
    return FakeGame(image, function_at)


class ScanTest(unittest.TestCase):
    def test_the_three_sites(self):
        image, function_at = v.synthetic_image()
        r = v.scan(image, function_at)
        self.assertEqual([(s["offset"], s["kind"]) for s in r["sites"]],
                         [(0x2004, "float-const"), (0x2044, "float-imm"), (0x4004, "double-const")])

    def test_no_anchors_no_sites(self):
        image, function_at = v.synthetic_image()
        image.buf[0x8100:0x8110] = b"X" * 16
        self.assertEqual(v.scan(image, function_at)["sites"], [])


class PickGameTest(unittest.TestCase):
    def test_the_game_not_its_launcher_or_ui_helpers(self):
        """The 32-bit launcher listed first and the CEF helpers (children of the game): the game is chosen."""
        procs = [(10, 1, "BeamNG.drive.exe"), (30, 20, "BeamNG.drive.x64.exe"), (20, 10, "BeamNG.drive.x64.exe"),
                 (31, 20, "BeamNG.drive.x64.exe")]
        self.assertEqual(v.pick_game(procs), (20, "BeamNG.drive.x64.exe"))

    def test_only_the_launcher_name(self):
        self.assertEqual(v.pick_game([(10, 1, "BeamNG.drive.exe")]), (10, "BeamNG.drive.exe"))

    def test_nothing(self):
        self.assertIsNone(v.pick_game([]))


class ApplyTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.state = os.path.join(self.d.name, "state.json")

    def tearDown(self):
        self.d.cleanup()

    def test_patch_change_restore(self):
        g = game()
        original = bytes(g.mem)
        r = v.apply_to(g, 40000.0, self.state)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["sites"], 3)
        self.assertEqual(g.float_imm(), 40000.0)
        # the constants now point at our slot (float at +0, double at +8); the game's own 10000 is untouched
        self.assertEqual(g.const_target(0x2004), SLOT)
        self.assertEqual(g.const_target(0x4004), SLOT + 8)
        self.assertEqual(bytes(g.mem[0x9000:0x9004]), v.FAR_FLOAT)
        self.assertEqual(struct.unpack_from("<d", g.slot, 8)[0], 40000.0)
        # another distance: a live update, no scan
        r = v.apply_to(g, 25000.0, self.state)
        self.assertTrue(r["ok"], r)
        self.assertEqual(g.float_imm(), 25000.0)
        self.assertEqual(struct.unpack_from("<f", g.slot, 0)[0], 25000.0)
        # off: everything as it was, the slot freed, the state gone
        r = v.apply_to(g, None, self.state)
        self.assertTrue(r["ok"], r)
        self.assertEqual(bytes(g.mem), original)
        self.assertEqual(g.freed, [SLOT])
        self.assertFalse(os.path.exists(self.state))

    def test_off_without_a_patch_touches_nothing(self):
        g = game()
        before = bytes(g.mem)
        self.assertTrue(v.apply_to(g, None, self.state)["ok"])
        self.assertEqual(bytes(g.mem), before)
        self.assertEqual(g.pauses, 0)

    def test_a_state_from_another_game_session_is_not_used(self):
        g = game()
        v.apply_to(g, 40000.0, self.state)
        fresh = game()
        fresh.created = 8                       # (the game restarted: a new process, unpatched)
        r = v.apply_to(fresh, 30000.0, self.state)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["sites"], 3)         # (scanned and patched again)
        self.assertEqual(fresh.float_imm(), 30000.0)

    def test_too_many_sites_patch_nothing(self):
        g = game()
        before = bytes(g.mem)
        r = v.apply_to(g, 40000.0, self.state, max_sites=2)
        self.assertFalse(r["ok"])
        self.assertEqual(bytes(g.mem), before)
        self.assertEqual(g.pauses, 0)

    def test_unrecognised_game_patches_nothing(self):
        g = game()
        g.mem[0x8100:0x8110] = b"X" * 16
        before = bytes(g.mem)
        r = v.apply_to(g, 40000.0, self.state)
        self.assertFalse(r["ok"])
        self.assertIn("not recognised", r["message"])
        self.assertEqual(bytes(g.mem), before)

    def test_beamng_vrs_loaded(self):
        g = game()
        g.modules.append("beamng_vrs.dll")
        r = v.apply_to(g, 40000.0, self.state)
        self.assertFalse(r["ok"])
        self.assertEqual(g.pauses, 0)

    def test_distance_range(self):
        self.assertFalse(v.apply_to(game(), 50.0, self.state)["ok"])

    def test_bytes_changed_after_the_scan_are_left(self):
        """A site whose bytes differ from the scan's copy (the game changed them meanwhile) is skipped."""
        g = game()
        image, function_at, _ = g.load_image()
        sites = v.scan(image, function_at)["sites"]
        g.mem[0x2044:0x2048] = struct.pack("<f", 123.0)
        patched, _ = v.first_patch(g, image, sites, 40000.0)
        self.assertEqual(sorted(p["rva"] for p in patched), [0x2004, 0x4004])
        self.assertEqual(g.float_imm(), 123.0)


class PlatformTest(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "elsewhere only")
    def test_elsewhere_off_is_fine_and_a_distance_is_refused(self):
        self.assertTrue(v.apply(None)["ok"])
        self.assertFalse(v.apply(40000)["ok"])


if __name__ == "__main__":
    unittest.main()
