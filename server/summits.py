"""Mapped summits put back on the elevation tiles where the elevation model lost them.

Outside the national lidar models Mapterhorn's heights are Copernicus GLO-30, a radar surface model, and radar loses
near-vertical rock: around El Chalten (Patagonia) the spires stand 300-750 m short (Monte Fitz Roy 3405 m mapped,
2815 m the highest the tiles hold within 250 m; Cerro Torre 3128 m / 2508 m; Cerro Standhardt 3050 m / 2293 m),
while the broad summits beside them are within tens of metres (Cerro Gorra Blanca 56 m, Cerro Huemul 28 m). The
skyline of the place was a row of blunt lumps.

OpenStreetMap maps those summits with their heights (natural=peak / volcano + ele, through Overture's base/land
points, ODbL as the rest of the map data). Each one becomes a steep cone (SLOPE: 2.5 m up per metre across, ~68 deg)
standing from its mapped point to its mapped height, and a tile's ground is raised to it where it is lower:

    out = a + clip(cone - a, 0, cap)

so the ground is only ever raised, and where the elevation model already reaches a summit nothing changes. Safety:

- a summit counts only where its surroundings are mountains (RELIEF_M of relief within RELIEF_WINDOW_M, measured on
  the coarse GATE_ZOOM tile, the same for every tile that asks) and has a plausible height (ELE_RANGE);
- the raise is capped at that relief and MAX_RAISE_M (a typo in a summit's height cannot make a tower out of a hill);
- a region (a GATE_ZOOM tile) with less than REGION_RELIEF_M of relief asks no summits at all: flat country never
  reads Overture for this.

Coarse tiles (the far field's, zoom < GLOBAL_ZOOM) get each cone widened by DILATE_PX of their pixels: the far
levels sample them every two pixels or so, and a 128 m vertex grid otherwise steps over a 150 m spire. Tiles coarser
than MIN_ZOOM are left as they are (beyond ~40 km).

A region's summits are kept on disk (<cache>/summits/v<VERSION>/<release>/<z>/<x>/<y>.json), shared by the server's
processes. When they cannot be read (offline, Overture failing) the tile is left as it is and the caller is told
(apply's second value False), so the Dem does not mirror that tile. BNE_SUMMITS=off turns it all off.
"""
import json
import logging
import math
import os
import threading
import time

import numpy as np

import dmath
import dnp

log = logging.getLogger("earthd.summits")

VERSION = 1
LAYER = "summits"
SLOPE = 2.5                 # m of height per m from the summit (the cone's flank; El Chalten's towers: 60-80 deg)
MAX_RAISE_M = 900.0         # never raise the ground more than this
RELIEF_M = 300.0            # a summit counts only with this much relief within RELIEF_WINDOW_M of it ...
RELIEF_WINDOW_M = 1000.0
REGION_RELIEF_M = 300.0     # ... and a region is asked for summits only with this much relief in its gate tile
ELE_RANGE = (-450.0, 8900.0)
GATE_ZOOM = 10              # the region and gate tile (~25 km at 49 S): raw Mapterhorn, no correction
MIN_ZOOM = 9                # coarser tiles are left alone
DILATE_PX = 1.5             # coarse tiles (z < GLOBAL_ZOOM): the cone widened by this many of their pixels
RETRY_S = 60.0              # a region that could not be read is asked again after this
TILE = 512
M_PER_DEG = 111320.0


def enabled(environ=None):
    return (os.environ if environ is None else environ).get("BNE_SUMMITS", "1").strip().lower() not in (
        "0", "off", "false", "no")


def tile_bounds(z, x, y):
    """(lon0, lat0, lon1, lat1) of Web Mercator tile (z, x, y)."""
    n = 2.0 ** z

    def lat(t):
        return math.degrees(dmath.atan(dmath.sinh(math.pi * (1 - 2 * t / n))))
    return x / n * 360.0 - 180.0, lat(y + 1), (x + 1) / n * 360.0 - 180.0, lat(y)


def pixel_lonlat(z, x, y, size=TILE):
    """Pixel-centre longitudes (size,) and latitudes (size,) of tile (z, x, y)."""
    n = 2.0 ** z
    f = (np.arange(size) + 0.5) / size
    lon = (x + f) / n * 360.0 - 180.0
    lat = np.degrees(dnp.arctan(dnp.sinh(np.pi * (1 - 2 * (y + f) / n))))
    return lon, lat


def pixel_m(z, lat, size=TILE):
    return 40075016.686 * dmath.cos(math.radians(lat)) / (size * 2 ** z)


def gate(peaks, relief):
    """The summits of a region that count, [(lat, lon, ele, cap, name)]: peaks [(lat, lon, ele, name)], relief(lat,
    lon) the relief (m) within RELIEF_WINDOW_M of a point, or None where unknown."""
    out = []
    for lat, lon, ele, name in peaks:
        if not (ele == ele and ELE_RANGE[0] < ele < ELE_RANGE[1]):
            continue
        r = relief(lat, lon)
        if r is None or r < RELIEF_M:
            continue
        out.append((float(lat), float(lon), float(ele), float(min(MAX_RAISE_M, r)), name))
    return out


def raise_to(a, z, x, y, summits, dilate_m=0.0):
    """Tile a (z, x, y; float32 [rows north to south, cols west to east]) raised to the summits' cones, a new array
    (a itself when no cone reaches the tile)."""
    size = a.shape[0]
    lon, lat = pixel_lonlat(z, x, y, size)
    out = None
    for plat, plon, ele, cap, _ in summits:
        reach = cap / SLOPE + dilate_m
        mx = M_PER_DEG * dmath.cos(math.radians(plat))
        # the pixel window the cone can reach
        cols = np.nonzero(np.abs(lon - plon) * mx <= reach)[0]
        rows = np.nonzero(np.abs(lat - plat) * M_PER_DEG <= reach)[0]
        if not len(cols) or not len(rows):
            continue
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        dx = ((lon[c0:c1] - plon) * mx)[None, :]
        dy = ((lat[r0:r1] - plat) * M_PER_DEG)[:, None]
        d = np.maximum(dnp.hypot(dx, dy) - dilate_m, 0.0)
        cone = ele - SLOPE * d
        if out is None:
            out = np.array(a, np.float32, copy=True)
        w = out[r0:r1, c0:c1]
        w += np.clip(cone - w, 0.0, cap).astype(np.float32)
    return a if out is None else out


class Provider:
    """The summits of the regions around a tile, for one Dem (attach). reader: an Overture reader factory (tests)."""

    def __init__(self, cache_root, fetcher, release=None, reader=None):
        import overture
        self.release = release or overture.RELEASE
        self.dir = os.path.join(cache_root, "summits", f"v{VERSION}", self.release)
        self.raw_dir = os.path.join(cache_root, "mapdata", "raw")
        self.fetcher = fetcher
        self._reader_factory = reader
        self._reader = None
        self._mem = {}              # (x, y) of a GATE_ZOOM region -> its summits
        self._failed = {}           # (x, y) -> monotonic time it failed
        self._lock = threading.Lock()
        self._region_locks = {}

    # --- regions ----------------------------------------------------------------------------------------------
    def _path(self, x, y):
        return os.path.join(self.dir, str(GATE_ZOOM), str(x), f"{y}.json")

    def _reader_get(self):
        with self._lock:
            if self._reader is None:
                if self._reader_factory is not None:
                    self._reader = self._reader_factory()
                else:
                    import overture
                    self._reader = overture.Reader(self.raw_dir, self.fetcher, self.release)
            return self._reader

    def _query(self, x, y):
        """[(lat, lon, ele, name)] of the mapped summits in region (x, y)."""
        bounds = tile_bounds(GATE_ZOOM, x, y)

        class Cell:
            def bounds(self):
                return bounds

            def __str__(self):
                return f"summits {GATE_ZOOM}/{x}/{y}"
        feats, _ = self._reader_get().query(LAYER, Cell())
        ele = np.asarray(feats.attrs["elevation"], np.float64)
        names = list(feats.attrs["name"])
        lon0, lat0, lon1, lat1 = bounds
        out = []
        for i in range(len(ele)):
            la, lo = float(feats.attrs["cy"][i]), float(feats.attrs["cx"][i])
            if lon0 <= lo < lon1 and lat0 <= la < lat1:     # (each summit in one region only)
                out.append((la, lo, float(ele[i]), names[i] or ""))
        return out

    def region(self, dem, x, y):
        """The summits that count in region (x, y), or None when they could not be had (retried after RETRY_S)."""
        k = (x, y)
        got = self._mem.get(k)
        if got is not None:
            return got
        with self._lock:
            lk = self._region_locks.setdefault(k, threading.Lock())
        with lk:
            got = self._mem.get(k)
            if got is not None:
                return got
            t = self._failed.get(k)
            if t is not None and time.monotonic() - t < RETRY_S:
                return None
            path = self._path(x, y)
            try:
                with open(path, encoding="utf-8") as f:
                    got = [tuple(s) for s in json.load(f)["summits"]]
            except (OSError, ValueError, KeyError, TypeError):
                got = None
            if got is None:
                try:
                    got = self._build(dem, x, y)
                except Exception as e:      # (offline, Overture or Mapterhorn failing: the tiles stay as they are)
                    self._failed[k] = time.monotonic()
                    log.info("summits %d/%d/%d unavailable: %s: %s", GATE_ZOOM, x, y, type(e).__name__, e)
                    return None
                try:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump({"version": VERSION, "summits": got}, f, ensure_ascii=False)
                    os.replace(tmp, path)
                except OSError:
                    pass
            self._mem[k] = got
            return got

    def _build(self, dem, x, y):
        g = dem.gate_tile(GATE_ZOOM, x, y)
        if g is None:
            raise IOError("no gate tile")
        if float(g.max() - g.min()) < REGION_RELIEF_M:
            return []                       # flat country: no summits asked
        peaks = self._query(x, y)
        lon, lat = pixel_lonlat(GATE_ZOOM, x, y, g.shape[0])

        def relief(plat, plon):
            mx = M_PER_DEG * dmath.cos(math.radians(plat))
            cols = np.nonzero(np.abs(lon - plon) * mx <= RELIEF_WINDOW_M)[0]
            rows = np.nonzero(np.abs(lat - plat) * M_PER_DEG <= RELIEF_WINDOW_M)[0]
            if not len(cols) or not len(rows):
                return None
            w = g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
            return float(w.max() - w.min())
        out = gate(peaks, relief)
        log.info("summits %d/%d/%d: %d mapped, %d count", GATE_ZOOM, x, y, len(peaks), len(out))
        return out

    # --- tiles ------------------------------------------------------------------------------------------------
    def apply(self, dem, key, a):
        """(tile a raised to its summits, complete): complete False when a region's summits could not be had."""
        z, x, y = key
        if a is None or z < MIN_ZOOM:
            return a, True
        import dem as demmod
        lon0, lat0, lon1, lat1 = tile_bounds(z, x, y)
        mid = 0.5 * (lat0 + lat1)
        dil = DILATE_PX * pixel_m(z, mid, a.shape[0]) if z < demmod.GLOBAL_ZOOM else 0.0
        reach = MAX_RAISE_M / SLOPE + dil
        dlat = reach / M_PER_DEG
        dlon = reach / (M_PER_DEG * max(dmath.cos(math.radians(max(abs(lat0), abs(lat1)))), 1e-6))
        n = 2 ** GATE_ZOOM
        xs = range(int(math.floor((lon0 - dlon + 180.0) / 360.0 * n)), int(math.floor((lon1 + dlon + 180.0) / 360.0 * n)) + 1)

        def ty(lat):
            la = math.radians(max(-85.05, min(85.05, lat)))
            return int(math.floor((1 - dmath.asinh(dmath.tan(la)) / math.pi) / 2 * n))
        ys = range(max(0, ty(lat1 + dlat)), min(n - 1, ty(lat0 - dlat)) + 1)
        found, complete = [], True
        for rx in xs:
            for ry in ys:
                got = self.region(dem, rx % n, ry)
                if got is None:
                    complete = False
                else:
                    found.extend(got)
        if not found:
            return a, complete
        return raise_to(a, z, x, y, found, dil), complete


def attach(dem, cache_root, fetcher):
    """Turn the summits on for dem (a dem.Dem) unless BNE_SUMMITS=off; the same Provider for every Dem of a cache in
    this process."""
    if not enabled():
        return dem
    key = (os.path.abspath(cache_root), id(fetcher))
    with _PROVIDERS_LOCK:
        p = _PROVIDERS.get(key)
        if p is None:
            p = _PROVIDERS[key] = Provider(cache_root, fetcher)
    dem.summits = p
    return dem


_PROVIDERS = {}
_PROVIDERS_LOCK = threading.Lock()
