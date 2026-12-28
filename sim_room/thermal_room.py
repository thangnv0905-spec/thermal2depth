"""Simulated dark room seen by a virtual thermal camera (ray casting on the GPU, exact depth).

  Scene        room shell + boxes, built from a YAML description (room.yaml) or random_scene(seed)
  render()     camera pose -> apparent temperature (deg C) and z-depth (m)
  Camera       Boson+-like sensor: temperature -> 14-bit counts (gain, NETD, blur, fixed pattern, drift, NUC)
  trajectory() line / circle / corridor / waypoints -> list of camera poses (optical frame -> world)

World: z up, metres, floor at z = 0. Optical frame: x right, y down, z forward.
"""
import math

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
KINDS = ["plain", "brick", "curtain", "floor", "ceiling", "cardboard", "metal", "heater", "hot", "sheet", "checker", "person"]
KID = {k: i for i, k in enumerate(KINDS)}


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    """Degrees; yaw about z, then pitch about y, then roll about x."""
    a, b, c = np.radians([yaw, pitch, roll])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    return Rz @ Ry @ Rx


# ------------------------------------------------------------------------------------------------ scene
class Scene:
    """size = (Lx, Ly, Lz), centred on x = y = 0. walls: material + temperature of x-, x+, y-, y+, floor, ceiling."""

    def __init__(self, size, walls, objects, seed=0):
        self.size = np.asarray(size, float)
        self.lo = np.array([-self.size[0] / 2, -self.size[1] / 2, 0.0])
        self.hi = np.array([self.size[0] / 2, self.size[1] / 2, self.size[2]])
        self.walls, self.seed = walls, int(seed)
        self.boxes = []                                  # dicts: c, size, R, T, kind
        for o in objects:
            self.add(**o)
        self._tensors = None

    # objects -> primitive boxes ------------------------------------------------
    def box(self, c, size, R=None, T=21.5, kind="cardboard", shape="box"):
        self.boxes.append(dict(c=np.asarray(c, float), size=np.asarray(size, float),
                               R=np.eye(3) if R is None else R, T=float(T), kind=kind, shape=shape))
        self._tensors = None

    def add(self, type, pos=(0, 0), size=(0.4, 0.4, 0.4), yaw=0.0, pitch=0.0, temp=21.5, z=0.0, n=1, **kw):
        x, y = pos
        if type in ("box", "hot", "metal"):
            kind = {"box": "cardboard"}.get(type, type)
            self.box([x, y, z + size[2] / 2], size, rot(yaw, pitch), temp, kind)
        elif type == "stack":                            # n boxes on top of each other, slightly turned
            h, r = z, np.random.default_rng(int(abs(x * 1000) + abs(y * 77)) + 1)
            for i in range(int(n)):
                s = np.array(size) * (1 - 0.12 * i) * np.array([1, 1, r.uniform(0.8, 1.1)])
                self.box([x + r.uniform(-.03, .03), y + r.uniform(-.03, .03), h + s[2] / 2], s,
                         rot(yaw + r.uniform(-12, 12)), temp + r.uniform(-.2, .2))
                h += s[2]
        elif type == "open_box":                         # box with raised flaps
            self.box([x, y, z + size[2] / 2], size, rot(yaw), temp)
            R = rot(yaw)
            for sgn in (-1, 1):
                Rf = R @ rot(0, sgn * 30)
                c = np.array([x, y, z + size[2]]) + R @ np.array([sgn * (size[0] / 2 + .05), 0, .09])
                self.box(c, [.012, size[1], .22], Rf, temp + .1)
        elif type == "sheet":                            # flat cardboard / mat on the floor
            self.box([x, y, z + size[2] / 2], size, rot(yaw, pitch), temp, "sheet")
        elif type == "panel":                            # leaning board
            self.box([x, y, z + size[2] / 2 * math.cos(math.radians(pitch))], size, rot(yaw, pitch), temp, "sheet")
        elif type == "table":
            L, Wd, Ht = size
            R = rot(yaw)
            self.box([x, y, z + Ht - .02], [L, Wd, .04], R, temp, "sheet")
            for sx in (-1, 1):
                for sy in (-1, 1):
                    c = np.array([x, y, z + Ht / 2 - .02]) + R @ np.array([sx * (L / 2 - .05), sy * (Wd / 2 - .05), 0])
                    self.box(c, [.05, .05, Ht - .04], R, temp - .4, "metal")
        elif type == "truss":                            # vertical lattice column
            w, H = size[0], size[2]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    self.box([x + sx * w / 2, y + sy * w / 2, z + H / 2], [.045, .045, H], None, temp, "metal")
            k = max(3, int(H / .4))
            for i in range(k):
                zc = z + (i + .5) * H / k
                ang = math.degrees(math.atan2(H / k, w)) * (1 if i % 2 else -1)
                for sy in (-1, 1):
                    self.box([x, y + sy * w / 2, zc], [math.hypot(w, H / k), .025, .025], rot(0, ang), temp, "metal")
        elif type == "beam":
            self.box([x, y, z], size, rot(yaw), temp, "metal")
        elif type == "lamp":
            self.box([x, y, z], [.12, .12, .1], rot(yaw), temp, "hot")
        elif type == "checker":
            self.box([x, y, z + size[2] / 2], size, rot(yaw, pitch), temp, "checker")
        elif type in ("person", "person_sit"):           # ellipsoids; faces +x at yaw 0; temp = clothes
            R, sit = rot(yaw), type == "person_sit"
            hip = .50 if sit else .90
            parts = [((0, 0, hip + .32), (.27, .40, .74), 0, 0), ((.01, 0, hip + .74), (.20, .16, .26), 0, 4.0),   # torso, head
                     ((-.02, 0, hip + .80), (.21, .175, .20), 0, -.5), ((.0, 0, hip + .60), (.12, .12, .16), 0, 3.5)]  # hair, neck
            for sy in (-1, 1):
                parts += [((.03, sy * .23, hip + .38), (.12, .11, .36), 0, -.3), ((.14, sy * .22, hip + .16), (.32, .09, .09), 15, 2.0)]
                parts += ([((.22, sy * .10, hip), (.52, .17, .17), 0, -.8), ((.44, sy * .10, hip / 2), (.13, .12, .54), 0, -1.6)] if sit else
                          [((0, sy * .10, .67), (.18, .17, .56), 0, -.8), ((0, sy * .10, .25), (.13, .12, .52), 0, -1.6)])
            for c, sz, pt, dT in parts:
                self.box(np.array([x, y, z]) + R @ np.array(c), sz, R @ rot(0, pt), temp + dT, "person", "ellipsoid")
        elif type == "chair":
            R = rot(yaw)
            at = lambda *c: np.array([x, y, z]) + R @ np.array(c)
            self.box(at(0, 0, .45), [.44, .44, .05], R, temp, "sheet")
            self.box(at(-.21, 0, .72), [.04, .42, .46], R @ rot(0, -8), temp, "sheet")
            for sx in (-1, 1):
                for sy in (-1, 1):
                    self.box(at(sx * .19, sy * .19, .21), [.03, .03, .42], R, temp - .5, "metal")
        elif type == "shelf":                            # rack: posts, boards, boxes on the boards
            R, (L, D, H), k = rot(yaw), size, max(2, int(n))
            at = lambda *c: np.array([x, y, z]) + R @ np.array(c)
            rg = np.random.default_rng(int(abs(x * 1000) + abs(y * 77)) + 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    self.box(at(sx * (L / 2 - .02), sy * (D / 2 - .02), H / 2), [.04, .04, H], R, temp - .9, "metal")
            for i in range(k):
                zb = .08 + i * (H - .1) / k
                self.box(at(0, 0, zb), [L, D, .03], R, temp - .6, "sheet")
                a = -L / 2 + .08
                while a < L / 2 - .3:
                    w, gap = rg.uniform(.25, .5), rg.uniform(.02, .25)
                    hh = min((H - .1) / k * rg.uniform(.45, .85), .6)
                    if a + w < L / 2 - .05:
                        self.box(at(a + w / 2, rg.uniform(-.05, .05), zb + .015 + hh / 2), [w, D * rg.uniform(.6, .9), hh], R, temp + rg.uniform(-.3, .3))
                    a += w + gap
        elif type == "monitor":                          # warm screen on a foot; faces +x at yaw 0
            R = rot(yaw)
            self.box(np.array([x, y, z + .30]), [.04, .55, .33], R, temp, "metal")
            self.box(np.array([x, y, z + .07]), [.05, .06, .14], R, temp - 4, "metal")
        elif type == "foil":                             # aluminium strip: low emissivity, looks cold
            self.box([x, y, z + size[2] / 2], size, rot(yaw), temp, "metal")
        elif type == "column":
            self.box([x, y, z + size[2] / 2], size, rot(yaw), temp, "plain")
        else:
            raise ValueError(f"unknown object type {type!r}")

    def tensors(self):
        if self._tensors is None:
            f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)
            b = self.boxes
            self._tensors = dict(c=f([o["c"] for o in b]), h=f([o["size"] / 2 for o in b]), R=f([o["R"] for o in b]),
                                 T=f([o["T"] for o in b]), kind=torch.tensor([KID[o["kind"]] for o in b], device=DEV))
        return self._tensors

    def free(self, x, y, margin=0.45, zmax=1.7, zmin=0.75):
        """True when a camera at (x, y) keeps `margin` from walls and from everything between zmin and zmax."""
        if min(x - self.lo[0], self.hi[0] - x, y - self.lo[1], self.hi[1] - y) < margin:
            return False
        for o in self.boxes:
            ext = np.abs(o["R"]) @ (o["size"] / 2)
            if o["c"][2] + ext[2] < zmin or o["c"][2] - ext[2] > zmax:
                continue
            d = np.maximum(np.abs(np.array([x, y]) - o["c"][:2]) - ext[:2], 0)
            if np.hypot(*d) < margin:
                return False
        return True


def scene_from_config(cfg):
    r = cfg["room"]
    return Scene(r["size"], r["walls"], cfg["objects"], r.get("seed", 0))


def random_scene(seed, big=False):
    """A different room of the same style as the dataset: used only to make TRAINING rooms. big: halls of up to 18 x 13 m."""
    r = np.random.default_rng(seed)
    u = r.uniform
    size = [u(5.5, 10), u(4.5, 8.5), u(2.6, 3.8)]
    if big:                                              # own generator: the rooms of the other styles do not change
        rb = np.random.default_rng(seed + 31)
        size = [rb.uniform(8, 18), rb.uniform(7, 13), rb.uniform(2.6, 5)]
    more, wide = (2, size[1] / 4) if big else (1, 1)
    base = u(20, 22)
    names = ["x-", "x+", "y-", "y+"]
    mats = list(r.choice(["plain", "brick", "curtain"], 4, p=[.5, .25, .25]))
    walls = {k: dict(material=str(m), temp=float(base + u(-.7, .5)), hot=float(u(2, 12)), skirting=bool(u() < .6))
             for k, m in zip(names, mats)}
    walls["floor"] = dict(material="floor", temp=float(base + u(-.4, .9)))
    walls["ceiling"] = dict(material="ceiling", temp=float(base + u(-.6, .6)))
    s = Scene(size, walls, [], seed)
    hx, hy = size[0] / 2, size[1] / 2
    tb = base + u(.0, 1.2)
    # cluster(s) of boxes along the walls, as in the dataset, plus free-standing ones
    for _ in range(r.integers(1, 5) * more):
        side, along = r.integers(4), u(-.6, .6) * wide
        for _ in range(r.integers(2, 8)):
            t, d = along + u(-1.3, 1.3), u(.35, 1.3)
            x, y = [(-hx + d, t), (hx - d, t), (t, -hy + d), (t, hy - d)][side]
            if abs(x) > hx - .3 or abs(y) > hy - .3:
                continue
            sz = [u(.25, .65), u(.25, .6), u(.25, .9)]
            kind = r.choice(["box", "stack", "open_box"], p=[.45, .35, .2])
            s.add(str(kind), (x, y), sz, u(-45, 45), temp=tb + u(-.4, .4), n=int(r.integers(2, 4)))
    for _ in range(r.integers(2, 9) * more):
        s.add(str(r.choice(["box", "stack", "open_box"])), (u(-hx + .5, hx - .5), u(-hy + .5, hy - .5)),
              [u(.2, .6), u(.2, .6), u(.2, .8)], u(0, 180), temp=tb + u(-.6, .6), n=int(r.integers(1, 4)))
    for _ in range(r.integers(0, 5)):
        s.add("sheet", (u(-hx + 1, hx - 1), u(-hy + 1, hy - 1)), [u(.8, 3), u(.6, 2), .012], u(0, 180), temp=base + u(-1, 1))
    for _ in range(r.integers(0, 3)):
        s.add("panel", (u(-hx + .6, hx - .6), u(-hy + .6, hy - .6)), [.02, u(.5, 1.2), u(.6, 1.6)], u(0, 360), u(8, 35), temp=tb + u(-.5, .5))
    for _ in range(r.integers(0, 3)):
        s.add("table", (u(-hx + 1, hx - 1), u(-hy + 1, hy - 1)), [u(.8, 1.6), u(.5, .9), u(.5, .8)], u(0, 180), temp=tb + u(-.6, .8))
    for _ in range(r.integers(0, 3)):
        s.add("truss", (r.choice([-1, 1]) * (hx - u(.2, .5)), r.choice([-1, 1]) * (hy - u(.2, .5))), [u(.2, .32), 0, size[2]], temp=base + u(-.8, .3))
    for _ in range(r.integers(0, 3)):
        s.add("hot", (u(-hx + .7, hx - .7), u(-hy + .7, hy - .7)), [u(.08, .3), u(.08, .3), u(.15, .5)], u(0, 90), temp=base + u(5, 18))
    if u() < .25:
        s.add("checker", (u(-hx + .8, hx - .8), u(-hy + .8, hy - .8)), [.02, .7, .6], u(0, 360), u(0, 20), temp=base + u(3, 8), z=u(0, .5))
    for _ in range(r.integers(0, 7)):
        s.add("lamp", (u(-hx + .5, hx - .5), u(-hy + .5, hy - .5)), z=size[2] - .1, temp=base + u(3, 12))
    if u() < .5:
        for sy in (-1, 1):
            s.add("beam", (0, sy * (hy - .35)), [size[0], .05, .05], z=size[2] - u(.2, .5), temp=base + u(-.8, .3))
    return s


def random_scene2(seed, big=False):
    """random_scene + what other rooms contain: partitions that make corridors, columns, shelves, people, office
    furniture, cold foil, hot objects. TRAINING rooms only; the rooms in rooms/ are never copied here."""
    s = random_scene(seed, big)
    r = np.random.default_rng(seed + 77)
    u = r.uniform
    hx, hy = s.size[0] / 2, s.size[1] / 2
    base = float(s.walls["ceiling"]["temp"])
    if u() < .5:                                         # 1-3 partitions, along x or y, open at one end or both
        n, ax = int(r.integers(1, 4)), int(r.integers(2))
        L, W = (2 * hx, 2 * hy) if ax == 0 else (2 * hy, 2 * hx)
        n = min(n, int(W / 1.7) - 1)
        for i in range(max(n, 1)):
            off = -W / 2 + W * (i + 1) / (max(n, 1) + 1) + u(-.25, .25)
            ln, th, h = L * u(.45, .75), u(.06, .2), u(1.6, s.size[2])
            mid = (L - ln) / 2 * r.choice([-1, 1, u(-.6, .6)])
            pos, size = ((mid, off), [ln, th, h]) if ax == 0 else ((off, mid), [th, ln, h])
            T = base + u(-.5, .7)
            s.add("column", pos, size, u(-3, 3), temp=T)
            for _ in range(r.integers(0, 6)):            # boxes and foil strips along it
                t, sg = u(-ln / 2, ln / 2) * .9, r.choice([-1, 1])
                q = lambda d: (mid + t, off + sg * (th / 2 + d)) if ax == 0 else (off + sg * (th / 2 + d), mid + t)
                if u() < .35:
                    sz = [u(.2, .5), .012, u(.1, .3)]
                    s.add("foil", q(.02), sz, 0 if ax == 0 else 90, temp=base - u(1, 5), z=u(.5, 1.6))
                else:
                    s.add(str(r.choice(["box", "stack", "open_box"])), q(.28), [u(.25, .45), u(.25, .4), u(.3, 1.2)],
                          u(-15, 15), temp=base + u(.2, 1.6), n=int(r.integers(1, 4)))
    at = lambda m=.6: (u(-hx + m, hx - m), u(-hy + m, hy - m))
    for _ in range(r.integers(0, 4) if u() < .4 else 0):
        w = u(.2, .6)
        s.add("column", at(), [w, w * u(.6, 1.4), s.size[2]], u(0, 90), temp=base + u(-.6, .8))
    for _ in range(r.integers(1, 4) if u() < .35 else 0):
        s.add("shelf", at(.7), [u(.9, 2), u(.35, .55), u(1.4, 2.2)], float(r.choice([0, 90])) + u(-5, 5), temp=base + u(.2, 1.2), n=int(r.integers(3, 5)))
    for _ in range(r.integers(1, 4) if u() < .35 else 0):
        s.add(str(r.choice(["person", "person_sit"])), at(), yaw=u(0, 360), temp=base + u(6, 10))
    if u() < .3:
        for _ in range(r.integers(1, 4)):
            x, y = at(1.0)
            a, h = u(0, 360), u(.68, .78)
            s.add("table", (x, y), [u(1, 1.6), u(.6, .8), h], a, temp=base + u(-.2, .8))
            s.add("monitor", (x, y), yaw=a + 90, temp=base + u(5, 12), z=h)
            s.add("chair", (x + u(-.9, .9), y + u(-.9, .9)), yaw=u(0, 360), temp=base + u(0, 2))
    for _ in range(r.integers(0, 3)):
        s.add("hot", at(.7), [u(.1, .5), u(.1, .5), u(.15, .8)], u(0, 90), temp=base + u(8, 45))
    return s


# ------------------------------------------------------------------------------------------------ render
def _hash(i, seed):
    n = (i[..., 0] * 374761393 + i[..., 1] * 668265263 + i[..., 2] * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF).float() / 65535


def noise(p, seed):
    """Smooth value noise in [-1, 1], fixed in the world."""
    q = torch.floor(p).long()
    f = p - q
    f = f * f * (3 - 2 * f)
    o = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = ((f[..., 0] if a else 1 - f[..., 0]) * (f[..., 1] if b else 1 - f[..., 1])
                     * (f[..., 2] if c else 1 - f[..., 2]))
                o = o + w * _hash(q + torch.tensor([a, b, c], device=p.device), seed)
    return o * 2 - 1


def _rect(b, T_wc, K, hw, ss):
    """Image rectangle (v0, v1, u0, u1), in sub-samples, covered by a box; None when it is out of view."""
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * b["size"] / 2
    p = (s @ np.asarray(b["R"]).T + b["c"] - T_wc[:3, 3]) @ T_wc[:3, :3]
    H, W = hw[0] * ss, hw[1] * ss
    if (p[:, 2] < .05).all():
        return None
    if (p[:, 2] < .05).any():
        return 0, H, 0, W
    u = (p[:, 0] / p[:, 2] * K[0, 0] + K[0, 2] + .5) * ss
    v = (p[:, 1] / p[:, 2] * K[1, 1] + K[1, 2] + .5) * ss
    r = max(0, int(v.min()) - 2), min(H, int(v.max()) + 3), max(0, int(u.min()) - 2), min(W, int(u.max()) + 3)
    return r if r[1] > r[0] and r[3] > r[2] else None


def _cast(o, dw, scene, T_wc, K, hw, ss):
    """Rays o + t*dw ([H,W,3]). dw has unit z in the camera frame, so t is the z-depth. Returns t, normal, id."""
    lo, hi = [torch.tensor(x, dtype=torch.float32, device=DEV) for x in (scene.lo, scene.hi)]
    dw = torch.where(dw.abs() < 1e-7, torch.full_like(dw, 1e-7), dw)
    t, ax = torch.where(dw > 0, (hi - o) / dw, (lo - o) / dw).min(-1)
    pos = dw.gather(-1, ax[..., None])[..., 0] > 0
    n = torch.zeros_like(dw).scatter_(-1, ax[..., None], -torch.sign(dw.gather(-1, ax[..., None])))
    hit = -(1 + ax * 2 + pos.long())                     # -1..-6: x-, x+, y-, y+, floor, ceiling
    # every box is tested only inside the image rectangle it projects to
    for i, b in enumerate(scene.boxes):
        r = _rect(b, T_wc, K, hw, ss)
        if r is None:
            continue
        sl = (slice(r[0], r[1]), slice(r[2], r[3]))
        R = torch.tensor(b["R"], dtype=torch.float32, device=DEV)
        h = torch.tensor(b["size"] / 2, dtype=torch.float32, device=DEV)
        ob = (o - torch.tensor(b["c"], dtype=torch.float32, device=DEV)) @ R
        db = dw[sl] @ R
        db = torch.where(db.abs() < 1e-7, torch.full_like(db, 1e-7), db)
        if b.get("shape") == "ellipsoid":
            oe, de = ob / h, db / h
            A, B, C = (de * de).sum(-1), (oe * de).sum(-1), float((oe * oe).sum()) - 1
            q = B * B - A * C
            tn = (-B - q.clamp(min=0).sqrt()) / A
            m = (q > 0) & (tn > .05) & (tn < t[sl])
            nb = (oe + de * tn[..., None]) / h
            nb = nb / nb.norm(dim=-1, keepdim=True)
            t[sl] = torch.where(m, tn, t[sl])
            n[sl] = torch.where(m[..., None], nb @ R.T, n[sl])
            hit[sl] = torch.where(m, torch.full_like(hit[sl], i), hit[sl])
            continue
        t1, t2 = (-h - ob) / db, (h - ob) / db
        tn, axb = torch.minimum(t1, t2).max(-1)
        tf = torch.maximum(t1, t2).amin(-1)
        m = (tn < tf) & (tn > .05) & (tn < t[sl])
        nb = torch.zeros_like(db).scatter_(-1, axb[..., None], -torch.sign(db.gather(-1, axb[..., None])))
        t[sl] = torch.where(m, tn, t[sl])
        n[sl] = torch.where(m[..., None], nb @ R.T, n[sl])
        hit[sl] = torch.where(m, torch.full_like(hit[sl], i), hit[sl])
    return t, n, hit


def _temperature(scene, p, n, hit, dn):
    T = torch.zeros(len(p), device=DEV)
    x, y, z = p.unbind(-1)
    H = float(scene.size[2])
    for i, key in enumerate(["x-", "x+", "y-", "y+", "floor", "ceiling"]):
        m = hit == -(i + 1)
        if not m.any():
            continue
        w = scene.walls[key]
        s, zz = (y if i < 2 else x)[m], z[m]
        v = torch.full_like(zz, float(w["temp"]))
        if i < 4:
            v = v + .5 * (zz / H - .5)                   # warmer air near the ceiling
        if w["material"] == "brick":
            row = torch.floor(zz / .10)
            joint = ((zz / .10) % 1 < .16) | (((s / .22) + .5 * (row % 2)) % 1 < .07)
            v = v - .5 + joint.float() * .22
        elif w["material"] == "curtain":
            fold = torch.sin(s * 23 + 2 * torch.sin(s * 5)) * .5 + torch.sin(s * 51) * .2
            win = (torch.sigmoid((zz - .28 * H) * 14) * torch.sigmoid((.88 * H - zz) * 14)
                   * (torch.sigmoid(torch.sin(s * 2.1 + scene.seed) * 9 - 1)))
            slat = .72 + .28 * torch.sin(zz * 40)
            v = v + .4 * fold + float(w.get("hot", 6)) * win * slat * (.75 + .35 * fold)
        elif w["material"] == "floor":
            pass
        if i < 4 and w.get("skirting", True):            # cold dark strip along the wall base
            sk = zz < .16
            v = torch.where(sk, torch.full_like(v, float(w["temp"]) - 1.4) + ((s / .55) % 1 < .08).float() * .8, v)
        T[m] = v
    m = hit >= 0
    if m.any():
        B, k = scene.tensors(), hit[m]
        loc = torch.einsum("pji,pj->pi", B["R"][k], p[m] - B["c"][k])
        rel = loc / B["h"][k]
        kind = B["kind"][k]
        v = B["T"][k].clone()
        nz = n[m][:, 2]
        side = (n[m] * torch.tensor([.5, .8, 0.], device=DEV)).sum(-1)
        card = (kind == KID["cardboard"]) | (kind == KID["sheet"])
        v = v + card.float() * (.25 * nz + .22 * side + .15 * rel[:, 2])
        seam = (kind == KID["cardboard"]) & ((loc[:, 0].abs() < .012) | (loc[:, 1].abs() < .012)) & (nz.abs() > .5)
        v = v - seam.float() * .3
        hot = kind == KID["hot"]
        v = torch.where(hot, v * 1.0 - (rel ** 2).sum(-1) * .06 * (v - 20), v)
        chk = (kind == KID["checker"]) & (((torch.floor(loc[:, 1] / .07) + torch.floor(loc[:, 2] / .07)) % 2) > 0)
        v = v - chk.float() * 4.0
        ppl = kind == KID["person"]                      # folds of the clothes, uneven skin
        v = v + ppl.float() * (.9 * noise(p[m] * 9 + 30, scene.seed + 7) + .3 * nz)
        T[m] = v
    # heat spilled by hot objects on their surroundings
    for o in scene.boxes:
        if o["kind"] == "hot" and o["c"][2] < 1.8:
            d2 = ((p - torch.tensor(o["c"], dtype=torch.float32, device=DEV)) ** 2).sum(-1)
            T = T + .035 * (o["T"] - 21) * torch.exp(-d2 / .35)
    sd = scene.seed
    T = T + .16 * noise(p * 1.3 + 50, sd + 1) + .07 * noise(p * 6 + 90, sd + 2) + .035 * noise(p * 28 + 70, sd + 3)
    cosi = (-(dn * n).sum(-1)).clamp(0, 1)
    em = .95 * (1 - (1 - cosi) ** 5)                     # Fresnel-like: grazing surfaces reflect the room
    return em * T + (1 - em) * (float(scene.walls["ceiling"]["temp"]) - .2)


@torch.no_grad()
def render(scene, T_wc, K, hw, ss=1, depth_only=False):
    """T_wc: optical -> world 4x4. K, hw: intrinsics and size of the output. ss: sub-samples per pixel side."""
    h, w = hw
    off = (torch.arange(ss, device=DEV, dtype=torch.float32) + .5) / ss - .5
    v = (torch.arange(h, device=DEV).float()[:, None] + off).reshape(-1)
    u = (torch.arange(w, device=DEV).float()[:, None] + off).reshape(-1)
    v, u = torch.meshgrid(v, u, indexing="ij")
    d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
    R = torch.tensor(T_wc[:3, :3], dtype=torch.float32, device=DEV)
    o = torch.tensor(T_wc[:3, 3], dtype=torch.float32, device=DEV)
    dw = d @ R.T
    t, n, hit = _cast(o, dw, scene, T_wc, K, hw, ss)
    if depth_only:
        return t
    p = o + dw * t[..., None]
    T = _temperature(scene, p.reshape(-1, 3), n.reshape(-1, 3), hit.reshape(-1),
                     (dw / dw.norm(dim=-1, keepdim=True)).reshape(-1, 3))
    return T.reshape(h * ss, w * ss)


# ------------------------------------------------------------------------------------------------ camera
class Camera:
    """FLIR Boson+-like shuttered, non-radiometric LWIR camera: temperature image -> 14-bit counts.

    The sensor (640x512) is binned 2x2 to the 320x256 frames stored in the dataset. The paper gives the
    model, the resolution and the shutter; it gives no noise figures. sim_room/camera.yaml holds the values
    fitted to the real sequences (sim_room/compare_camera.py); the defaults below are the older, noisier guess.

    slow_noise_mk / slow_tau: noise that changes over several frames (residual of the camera's own filtering).
    stripe: share of the row / column pattern in the fixed-pattern noise."""
    DEFAULTS = dict(width=640, height=512, binning=2, hfov_deg=68.5, base_counts=6150.0, gain_counts_per_c=38.0,
                    netd_mk=50.0, blur_px=1.0, fixed_pattern_mk=25.0, vignette_mk=120.0, drift_counts=0.4,
                    motion_blur=True, nuc_interval_s=0.0, nuc_freeze_s=0.4, fps=15.0,
                    slow_noise_mk=0.0, slow_tau=12.0, stripe=1.0)

    def __init__(self, seed=0, **kw):
        bad = set(kw) - set(self.DEFAULTS)
        if bad:
            raise ValueError(f"unknown camera parameters {sorted(bad)}")
        self.__dict__.update({**self.DEFAULTS, **kw})
        self.hw = (self.height // self.binning, self.width // self.binning)
        f = self.hw[1] / 2 / math.tan(math.radians(self.hfov_deg / 2))
        self.K = np.array([[f, 0, (self.hw[1] - 1) / 2], [0, f, (self.hw[0] - 1) / 2], [0, 0, 1.0]])
        self.g = torch.Generator(DEV).manual_seed(int(seed))
        S = (self.height, self.width)
        rn = lambda *s: torch.randn(*s, device=DEV, generator=self.g)
        v, u = torch.meshgrid(torch.linspace(-1, 1, S[0], device=DEV), torch.linspace(-1, 1, S[1], device=DEV), indexing="ij")
        self.fixed = (rn(*S) * .7 + (rn(1, S[1]) * .5 + rn(S[0], 1) * .3) * self.stripe) * self.fixed_pattern_mk / 1000 \
            - (u ** 2 + v ** 2) / 2 * self.vignette_mk / 1000
        k = torch.exp(-torch.arange(-4, 5, device=DEV).float() ** 2 / (2 * max(self.blur_px, 1e-3) ** 2))
        self.kern = k / k.sum()
        self.slow = rn(*S) * self.slow_noise_mk / 1000 if self.slow_noise_mk else 0.0
        self.offset, self.t, self.last, self.freeze = 0.0, 0.0, None, 0.0
        self.next_nuc = self.nuc_interval_s or float("inf")

    @torch.no_grad()
    def shoot(self, scene, T0, T1=None):
        """One frame. T1: pose of the previous frame (for motion blur). Returns (counts, frozen)."""
        rn = lambda *s: torch.randn(*s, device=DEV, generator=self.g)
        self.t += 1 / self.fps
        self.offset += self.drift_counts * float(rn(1))
        if self.t >= self.next_nuc:                      # shutter closes: image frozen, then the offset jumps
            self.freeze, self.next_nuc = self.nuc_freeze_s, self.t + self.nuc_interval_s
            self.offset = 30 * float(rn(1))
        if self.freeze > 0 and self.last is not None:
            self.freeze -= 1 / self.fps
            return self.last, True
        x = render(scene, T0, self.K, self.hw, ss=self.binning)
        if self.motion_blur and T1 is not None:
            # bolometer time constant (~10 ms) is a fraction of the frame time: blend with a pose 25 % back
            U, _, Vt = np.linalg.svd(.75 * T0[:3, :3] + .25 * T1[:3, :3])
            Tm = np.eye(4)
            Tm[:3, :3], Tm[:3, 3] = U @ Vt, .75 * T0[:3, 3] + .25 * T1[:3, 3]
            x = .5 * x + .5 * render(scene, Tm, self.K, self.hw, ss=self.binning)
        return self.sense(x), False

    @torch.no_grad()
    def sense(self, x):
        """Apparent temperature at sensor resolution -> 14-bit counts (optics, noise, binning)."""
        rn = lambda *s: torch.randn(*s, device=DEV, generator=self.g)
        if self.slow_noise_mk:
            a = math.exp(-1 / self.slow_tau)
            self.slow = a * self.slow + math.sqrt(1 - a * a) * self.slow_noise_mk / 1000 * rn(self.height, self.width)
        P = torch.nn.functional.pad(x[None, None], (4,) * 4, mode="replicate")
        x = torch.nn.functional.conv2d(torch.nn.functional.conv2d(P, self.kern[None, None, None]), self.kern[None, None, :, None])[0, 0]
        x = x + self.fixed + self.slow + rn(*x.shape) * self.netd_mk / 1000
        x = torch.nn.functional.avg_pool2d(x[None, None], self.binning)[0, 0]
        c = self.base_counts + self.offset + self.gain_counts_per_c * (x - 21.0)
        self.last = c.clamp(0, 16383).round().cpu().numpy().astype(np.uint16)
        return self.last

    def depth(self, scene, T):
        return render(scene, T, self.K, self.hw, ss=1, depth_only=True).cpu().numpy().astype(np.float32)


# ------------------------------------------------------------------------------------------------ motion
def look(pos, yaw, pitch=0.0, roll=0.0):
    """Radians. Optical -> world pose of a camera at pos looking along yaw/pitch."""
    f = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    r = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    d = np.cross(f, r)
    c, s = np.cos(roll), np.sin(roll)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = c * r + s * d, c * d - s * r, f, pos
    return T


def trajectory(cfg, fps):
    """cfg: type, speed (m/s), height, view, ... -> (N,4,4) poses, constant speed with a soft start and stop."""
    kind, h = cfg["type"], cfg.get("height", 1.1)
    s = np.linspace(0, 1, 4001)
    if kind == "line":                                   # back and forth
        a, b = np.array(cfg["start"], float), np.array(cfg["end"], float)
        k = (1 - np.cos(2 * np.pi * s * cfg.get("laps", 1))) / 2
        xy = a + k[:, None] * (b - a)
    elif kind == "circle":
        a = 2 * np.pi * s * cfg.get("laps", 1) + np.radians(cfg.get("phase_deg", 0))
        r = np.broadcast_to(cfg["radius"], 2)
        xy = np.array(cfg.get("center", [0, 0]), float) + np.stack([r[0] * np.cos(a), r[1] * np.sin(a)], 1)
    elif kind == "rings":                                # laps on one circle, starting and ending on it
        a = 2 * np.pi * s * cfg.get("laps", 3) + np.radians(cfg.get("phase_deg", 0))
        r = np.broadcast_to(cfg["radius"], 2)
        xy = np.array(cfg.get("center", [0, 0]), float) + np.stack([r[0] * np.cos(a), r[1] * np.sin(a)], 1)
    elif kind == "eight":                                # figure of eight
        a = 2 * np.pi * s * cfg.get("laps", 1) + np.radians(cfg.get("phase_deg", 0))
        r = np.broadcast_to(cfg["radius"], 2)
        xy = np.array(cfg.get("center", [0, 0]), float) + np.stack([r[0] * np.sin(a), r[1] * np.sin(2 * a)], 1)
    elif kind == "serpentine":                           # corridors at the given y, joined by half circles
        x0, x1 = cfg["x"]
        P = []
        for i, y in enumerate(cfg["y"]):
            a, b = (x0, x1) if i % 2 == 0 else (x1, x0)
            P.append(np.stack([np.linspace(a, b, 400), np.full(400, float(y))], 1))
            if i + 1 < len(cfg["y"]):
                y2, sg = cfg["y"][i + 1], (1 if b == x1 else -1)
                t = np.linspace(0, np.pi, 200)[1:-1]
                rr = abs(y2 - y) / 2
                P.append(np.stack([b + sg * rr * np.sin(t), (y + y2) / 2 + (y - y2) / 2 * np.cos(t)], 1))
        xy = np.concatenate(P)
    elif kind == "waypoints":
        from scipy.interpolate import CubicSpline
        P = np.array(cfg["points"], float)
        q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        closed = np.allclose(P[0], P[-1])
        n = int(cfg.get("laps", 1)) if closed else 1      # a closed path can be driven several times
        xy = CubicSpline(q / q[-1], P, bc_type="periodic" if closed else "natural", extrapolate="periodic" if closed else None)(
            np.linspace(0, n, 4000 * n + 1))
    else:
        raise ValueError(f"unknown trajectory type {kind!r}")
    # resample at constant speed (soft start/stop over 0.7 s)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    v, ramp = cfg.get("speed", .4), .7
    n = int(round((L[-1] / v + ramp) * fps)) + 1
    tt = np.arange(n) / fps
    vel = np.clip(np.minimum(tt / ramp, (tt[-1] - tt) / ramp), 0, 1)
    if "lift_from" in cfg:                               # stand still for 3.5 s at both ends while z changes
        k = int(3.5 * fps)
        n, vel = n + 2 * k, np.r_[np.zeros(k), vel, np.zeros(k)]
        tt = np.arange(n) / fps
    d = np.r_[0, np.cumsum((vel[1:] + vel[:-1]) / 2)]
    d = d / d[-1] * L[-1]
    xy = np.stack([np.interp(d, L, xy[:, i]) for i in range(2)], 1)
    # viewing direction
    view = cfg.get("view", "fixed")
    if view == "forward":                                # along the motion
        g = np.gradient(xy, axis=0)
        ok = np.linalg.norm(g, axis=1) > 1e-6
        yaw = np.interp(np.arange(n), np.flatnonzero(ok), np.unwrap(np.arctan2(g[ok, 1], g[ok, 0])))
        yaw = np.convolve(np.pad(yaw, 7, mode="edge"), np.ones(15) / 15, "valid") + np.radians(cfg.get("yaw_deg", 0))
    elif view == "point":                                # keep looking at a point of the room
        g = np.array(cfg["look_at"], float) - xy
        yaw = np.unwrap(np.arctan2(g[:, 1], g[:, 0]))
    else:
        yaw = np.full(n, np.radians(cfg.get("yaw_deg", 0.0)))
    # small smooth hand-held / robot sway, zero at the start
    w = cfg.get("sway", 1.0) * np.clip(tt / 1.0, 0, 1)
    sway_f = cfg.get("sway_freq", 1.0)
    sw = lambda f, p: np.sin(2 * np.pi * f * sway_f * tt + p) - np.sin(p)
    yaw = yaw + w * np.radians(1.5) * sw(.31, .4)
    pitch = np.radians(cfg.get("pitch_deg", -8.0)) + w * np.radians(1.2) * sw(.43, 1.1)
    roll = w * np.radians(.8) * sw(.37, 2.0)
    z = h + w * cfg.get("sway_z", .02) * (sw(.9, .7) if "sway_z" not in cfg else .5 * sw(.09, .7) + .5 * sw(.21, .2))
    if "lift_from" in cfg:                               # picked up at the start, put down at the end (Fig. 7)
        q = np.clip(np.minimum(tt - 1, tt[-1] - tt - 1) / 2.5, 0, 1)
        z = cfg["lift_from"] + (z - cfg["lift_from"]) * q * q * (3 - 2 * q)
    if cfg.get("wander"):                                # slow sideways drift of a hand-held camera
        xy = xy + np.stack([0 * tt, w * cfg["wander"] * (sw(.05, .3) + .5 * sw(.13, 1.0))], 1)
    return np.array([look([x, y, zz], a, b, c) for (x, y), zz, a, b, c in zip(xy, z, yaw, pitch, roll)])


def random_trajectory(scene, seed, n, K, hw, fps=15.0, good=2.4, far=2.5):
    """Random walk whose views are not just a blank wall at arm's length (best of a few tries)."""
    best = None
    for i in range(12):
        P = _random_walk(scene, seed + 10_000 + 977 * i, n, fps)
        q = [render(scene, T, K, hw, depth_only=True)[::8, ::8] for T in P[::max(1, n // 5)]]
        score = float(np.mean([min(float(d.median()), far) + min(float(d.std()), 1.0) for d in q]))
        if best is None or score > best[0]:
            best = (score, P)
        if score > good:
            break
    return best[1]


def _random_walk(scene, seed, n, fps):
    """Smooth random motion through the free space of a training room, with turns and tilts."""
    r = np.random.default_rng(seed)
    for _ in range(400):
        p = [r.uniform(scene.lo[i] + .5, scene.hi[i] - .5) for i in range(2)]
        if scene.free(*p):
            break
    else:
        p = [0.0, 0.0]
    z, yaw = r.uniform(.7, 1.7), r.uniform(-np.pi, np.pi)
    vmax, wmax = r.uniform(.15, .8), np.radians(r.uniform(5, 45))
    c = lambda k: np.interp(np.arange(n), np.linspace(0, n - 1, max(3, n // 12)), r.uniform(-1, 1, max(3, n // 12)) * k)
    w, side, fwd, pt, rl, vz = c(wmax), c(vmax * .7), c(vmax), c(np.radians(12)), c(np.radians(6)), c(.15)
    out = []
    for k in range(n):
        out.append(look([p[0], p[1], z], yaw, np.radians(-8) + pt[k], rl[k]))
        dx = (np.cos(yaw) * fwd[k] - np.sin(yaw) * side[k]) / fps
        dy = (np.sin(yaw) * fwd[k] + np.cos(yaw) * side[k]) / fps
        if scene.free(p[0] + dx, p[1] + dy, .35):
            p = [p[0] + dx, p[1] + dy]
        yaw += w[k] / fps
        z = float(np.clip(z + vz[k] / fps, .5, 2.0))
    return np.array(out)
