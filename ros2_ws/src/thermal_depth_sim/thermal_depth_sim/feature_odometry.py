"""Feature-based thermal odometry (causal): corners tracked on the thermal image + metric depth from the network.

ICP (odometry.py) uses only the SHAPE of the depth map, so every flicker of the predicted depth moves the
camera. Here the motion comes from corners followed on the thermal image, which are accurate to a fraction of a
pixel, and depth only gives the distance (scale) of each corner, averaged over many corners and keyframes. This
is the principle of the RGB-D mode of ORB-SLAM3 used in the paper, reduced to tracking + local bundle adjustment.

  frame     KLT tracks from the previous frame, refined against the last keyframe, forward-backward check
            -> pose from reprojection + depth residuals (robust Gauss-Newton)
  keyframe  new corners -> landmarks (back-projected with the depth map)
            -> bundle adjustment over the last `window` keyframes and their landmarks
  revisit   a keyframe near an old one is matched against it (SIFT + PnP); the pose graph then removes the drift
"""
from collections import deque

import cv2
import numpy as np


def _skew(v):
    O = np.zeros(len(v))
    return np.stack([np.stack([O, -v[:, 2], v[:, 1]], 1), np.stack([v[:, 2], O, -v[:, 0]], 1),
                     np.stack([-v[:, 1], v[:, 0], O], 1)], 1)


def _exp(d):
    """Left perturbation (translation, rotation vector) -> 4x4."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(np.asarray(d[3:], float))[0], d[:3]
    return T


def to_u8(raw, floor=4.0, sigma=14, blur=1.0):
    """Counts -> 8 bit by LOCAL mean / contrast. A stretch over the whole image would change every pixel as soon as a
    hot object enters the view, and all tracks would be lost. floor (counts): keeps sensor noise on blank walls low."""
    x = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), blur)
    m = cv2.GaussianBlur(x, (0, 0), sigma)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur((x - m) ** 2, (0, 0), sigma), 0))
    return np.clip(128 + 45 * (x - m) / (sd + floor), 0, 255).astype(np.uint8)


class FeatureOdometry:
    # quality, sigma_px, kf_flow: weak corners (bare floor) stick to the fixed pattern of the sensor by up to 1 px per frame,
    # which turned the camera by ~2 deg in every U-turn. Stronger corners, a tighter residual and longer keyframes halve
    # this. Chosen with exact depth on simulated rooms 1, 2, 3, 6, 7; on 15 real sequences about equal to the old values.
    def __init__(self, K, height, width, max_points=350, min_dist=8, quality=.01, sigma_px=.5, sigma_depth=.15,
                 window=10, kf_flow=25.0, kf_min_ratio=.65, min_points=12, max_depth=10.0, ba_iters=6,
                 loop=True, loop_min_inliers=25, blur=1.0, floor=4.0, fpn_rate=1 / 30, fpn_clip=1.5):
        self.K = np.asarray(K, float)
        self.H, self.W = int(height), int(width)
        self.max_points, self.min_dist, self.quality = max_points, min_dist, quality
        self.sp, self.sd, self.window = sigma_px, sigma_depth, window
        self.kf_flow, self.kf_min_ratio, self.min_points = kf_flow, kf_min_ratio, min_points
        self.max_depth, self.ba_iters = max_depth, ba_iters
        self.loop, self.loop_min_inliers = loop, loop_min_inliers
        self.blur, self.floor, self.fpn_rate, self.fpn_clip = blur, floor, fpn_rate, fpn_clip
        self.sift = cv2.SIFT_create(600, contrastThreshold=.01)
        self.lk = dict(winSize=(17, 17), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
        self.reset()

    def reset(self, init_pose=None):
        self.pose = np.eye(4) if init_pose is None else np.asarray(init_pose, float).copy()   # camera -> world
        self.vel = np.eye(4)
        self.img = None
        self.pts = np.zeros((0, 2), np.float32)          # active tracks in the current frame
        self.ids = np.zeros(0, int)
        self.X = {}                                      # landmark id -> world point
        self.kfs = deque(maxlen=self.window)             # dicts: T_cw, ids, uv, d, s
        self.fpn = None                                  # sensor pattern that stands still in the image
        self.nodes = []                                  # every keyframe: T_wc, cam-frame points, descriptors, edge to the previous
        self.loops = []                                  # (i, j, T_ij, inliers)
        self.frames = []                                 # (keyframe index, pose relative to it) of every frame
        self.held, self.since_loop, self.n_loops = 0, 0, 0
        self.next_id, self.n_fail, self.n_kf, self.n_dup = 0, 0, 0, 0

    # ------------------------------------------------------------------ geometry
    def _depth_at(self, depth, uv):
        """Median depth in 5x5 around each corner, and its relative spread (large on object edges)."""
        q = np.rint(uv).astype(int)
        o = np.arange(-2, 3)
        v = np.clip(q[:, 1, None, None] + o[None, :, None], 0, self.H - 1)
        u = np.clip(q[:, 0, None, None] + o[None, None, :], 0, self.W - 1)
        p = depth[v, u].reshape(len(uv), -1)
        d = np.median(p, 1)
        s = (np.percentile(p, 80, axis=1) - np.percentile(p, 20, axis=1)) / np.maximum(d, .1)
        d = np.where(np.isfinite(d) & (d > .2) & (d < self.max_depth), d, np.nan)
        return d, s

    def _lin(self, Xc, uv, d, s):
        """Residuals (N,3) and Jacobian wrt the point in the camera frame (N,3,3), robust weights applied."""
        z = np.maximum(Xc[:, 2], .05)
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        r = np.zeros((len(Xc), 3))
        r[:, 0] = (fx * Xc[:, 0] / z + cx - uv[:, 0]) / self.sp
        r[:, 1] = (fy * Xc[:, 1] / z + cy - uv[:, 1]) / self.sp
        ok = np.isfinite(d)
        dd, sg = np.where(ok, d, 1.0), self.sd + s
        r[:, 2] = np.where(ok, (z - dd) / (sg * dd), 0)
        J = np.zeros((len(Xc), 3, 3))
        J[:, 0, 0], J[:, 0, 2] = fx / z / self.sp, -fx * Xc[:, 0] / z ** 2 / self.sp
        J[:, 1, 1], J[:, 1, 2] = fy / z / self.sp, -fy * Xc[:, 1] / z ** 2 / self.sp
        J[:, 2, 2] = np.where(ok, 1 / (sg * dd), 0)
        e = np.linalg.norm(r[:, :2], axis=1)
        w = np.where(e < 1.5, 1, 1.5 / np.maximum(e, 1e-9)) * (e < 12)
        wd = 1 / (1 + r[:, 2] ** 2)                      # Cauchy: predicted depth has heavy tails
        W = np.sqrt(np.stack([w, w, wd], 1))
        return r * W, J * W[..., None], e

    def _solve_pose(self, T_cw, X, uv, d, s, iters=12):
        for _ in range(iters):
            Xc = X @ T_cw[:3, :3].T + T_cw[:3, 3]
            r, J, e = self._lin(Xc, uv, d, s)
            Jp = np.concatenate([J, -J @ _skew(Xc)], 2)
            A = np.einsum("nij,nik->jk", Jp, Jp) + 1e-6 * np.eye(6)
            dx = -np.linalg.solve(A, np.einsum("nij,ni->j", Jp, r))
            T_cw = _exp(dx) @ T_cw
            if np.abs(dx).max() < 1e-5:
                break
        Xc = X @ T_cw[:3, :3].T + T_cw[:3, 3]
        return T_cw, np.where(Xc[:, 2] > .05, self._lin(Xc, uv, d, s)[2], np.inf)

    def _bundle(self):
        """Local bundle adjustment: all keyframes of the window but the first, and their landmarks (Schur)."""
        n = len(self.kfs)
        if n < 2:
            return
        ids = np.concatenate([k["ids"] for k in self.kfs])
        cam = np.concatenate([np.full(len(k["ids"]), i) for i, k in enumerate(self.kfs)])
        uv, d, s = [np.concatenate([k[c] for k in self.kfs]) for c in ("uv", "d", "s")]
        uid, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
        keep = cnt[inv] >= 2
        uid, inv = np.unique(ids[keep], return_inverse=True)
        cam, uv, d, s = cam[keep], uv[keep], d[keep], s[keep]
        if len(uid) < self.min_points:
            return
        X = np.array([self.X[i] for i in uid])
        T = np.array([k["T_cw"] for k in self.kfs])
        lam, last = 1e-3, None

        def cost(T, X):
            Xc = np.einsum("nij,nj->ni", T[cam, :3, :3], X[inv]) + T[cam, :3, 3]
            r, J, e = self._lin(Xc, uv, d, s)
            c = np.where(e < 1.5, .5 * e ** 2, 1.5 * (np.minimum(e, 12) - .75)).sum()
            z = np.maximum(Xc[:, 2], .05)
            ok = np.isfinite(d)
            q = np.where(ok, (z - np.where(ok, d, 1)) / ((self.sd + s) * np.where(ok, d, 1)), 0)
            return c + .5 * np.log1p(q ** 2).sum(), Xc, r, J, e
        c0, Xc, r, J, e = cost(T, X)
        m = len(uid)
        for _ in range(self.ba_iters):
            Jp = np.concatenate([J, -J @ _skew(Xc)], 2)
            Jx = J @ T[cam, :3, :3]
            Hpp = np.zeros((n, 6, 6)); bp = np.zeros((n, 6))
            Hxx = np.zeros((m, 3, 3)); bx = np.zeros((m, 3)); Hpx = np.zeros((n, m, 6, 3))
            np.add.at(Hpp, cam, np.einsum("nij,nik->njk", Jp, Jp)); np.add.at(bp, cam, np.einsum("nij,ni->nj", Jp, r))
            np.add.at(Hxx, inv, np.einsum("nij,nik->njk", Jx, Jx)); np.add.at(bx, inv, np.einsum("nij,ni->nj", Jx, r))
            np.add.at(Hpx, (cam, inv), np.einsum("nij,nik->njk", Jp, Jx))
            Hi = np.linalg.inv(Hxx + (lam * np.trace(Hxx, axis1=1, axis2=2)[:, None, None] / 3 + 1e-6) * np.eye(3))
            G = np.einsum("pmij,mjk->pmik", Hpx, Hi)
            flat = lambda M: M.transpose(0, 2, 1, 3).reshape(6 * n, 3 * m)
            S = -(flat(G) @ flat(Hpx).T).reshape(n, 6, n, 6)
            for i in range(n):
                S[i, :, i] += Hpp[i] + lam * np.diag(np.diag(Hpp[i])) + 1e-6 * np.eye(6)
            g = bp - np.einsum("pmij,mj->pi", G, bx)
            f = 6 * (n - 1)
            dp = np.zeros((n, 6))
            dp[1:] = -np.linalg.solve(S.reshape(6 * n, 6 * n)[-f:, -f:], g.reshape(-1)[-f:]).reshape(-1, 6)
            dX = -np.einsum("mij,mj->mi", Hi, bx + np.einsum("pmij,pi->mj", Hpx, dp))
            T2, X2 = np.array([_exp(dp[i]) @ T[i] for i in range(n)]), X + dX
            new = cost(T2, X2)
            if new[0] < c0:
                T, X, done = T2, X2, c0 - new[0] < 1e-4 * c0
                c0, Xc, r, J, e = new
                lam = max(lam / 5, 1e-6)
                if done:
                    break
            else:
                lam *= 10
        for i, k in enumerate(self.kfs):
            k["T_cw"] = T[i]
        for i, x in zip(uid, X):
            self.X[i] = x
        bad = np.unique(uid[inv[(e > 4) | (Xc[:, 2] < .1)]])  # landmarks that do not fit: moving, slipped or on noise
        live = ~np.isin(self.ids, bad)
        self.pts, self.ids = self.pts[live], self.ids[live]
        self.pose = np.linalg.inv(T[-1])

    # ------------------------------------------------------------------ tracking
    def _track(self, img, guess=None):
        if not len(self.pts):
            return np.zeros(0, bool)
        p0 = self.pts.reshape(-1, 1, 2)
        p1 = p0.copy() if guess is None else guess.astype(np.float32).reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.img, img, p0, p1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk)
        pb, sb, _ = cv2.calcOpticalFlowPyrLK(img, self.img, p1, p0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk)
        ok = (st[:, 0] > 0) & (sb[:, 0] > 0) & (np.linalg.norm(pb - p0, axis=2)[:, 0] < .8)
        # remove the drift of frame-to-frame tracking: match again against the last keyframe
        k = self.kfs[-1]
        pos = {i: j for j, i in enumerate(k["ids"])}
        ref = np.array([pos.get(i, -1) for i in self.ids])
        sel = np.flatnonzero(ok & (ref >= 0))
        if len(sel):
            q0 = k["uv"][ref[sel]].astype(np.float32).reshape(-1, 1, 2)
            lk = dict(self.lk, maxLevel=0)
            q, s1, _ = cv2.calcOpticalFlowPyrLK(k["img"], img, q0, p1[sel].copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
            good = (s1[:, 0] > 0) & (np.linalg.norm(q - p1[sel], axis=2)[:, 0] < 1.5)
            p1[sel[good]] = q[good]
        p = p1[:, 0]
        ok &= (p[:, 0] > 4) & (p[:, 0] < self.W - 5) & (p[:, 1] > 4) & (p[:, 1] < self.H - 5)
        self.pts, self.ids = p[ok], self.ids[ok]
        return ok

    def _keyframe(self, img, depth):
        T_cw = np.linalg.inv(self.pose)
        room = self.max_points - len(self.pts)
        if room > 10:
            mask = np.zeros((self.H, self.W), np.uint8)
            mask[8:-8, 8:-8] = 255
            for u, v in self.pts:
                cv2.circle(mask, (int(u), int(v)), self.min_dist, 0, -1)
            c = cv2.goodFeaturesToTrack(img, room, self.quality, self.min_dist, mask=mask, blockSize=5)
            if c is not None:
                c = c[:, 0]
                d, _ = self._depth_at(depth, c)
                c, d = c[np.isfinite(d)], d[np.isfinite(d)]
                rays = np.c_[c, np.ones(len(c))] @ np.linalg.inv(self.K).T
                Xw = (rays * d[:, None]) @ self.pose[:3, :3].T + self.pose[:3, 3]
                new = np.arange(self.next_id, self.next_id + len(c))
                self.next_id += len(c)
                self.X.update(zip(new.tolist(), Xw))
                self.pts, self.ids = np.r_[self.pts, c.astype(np.float32)], np.r_[self.ids, new]
        d, s = self._depth_at(depth, self.pts)
        self.kfs.append(dict(T_cw=T_cw, ids=self.ids.copy(), uv=self.pts.astype(float).copy(), d=d, s=s, img=img))
        self.n_kf += 1
        self.n_at_kf = len(self.ids)
        self._bundle()
        self._node(img, depth)
        used = set(np.concatenate([k["ids"] for k in self.kfs]).tolist())
        self.X = {i: x for i, x in self.X.items() if i in used}

    def _clean(self, raw):
        """Remove the fixed / slowly changing pattern of the sensor (scene-based correction). It does not move with the
        scene, so on a blank wall its corners would pull the camera to a standstill. While the camera moves, the running
        (clipped, so median-like) mean of the fine image detail is this pattern; scene edges pass by and average out."""
        if not self.fpn_rate:
            return raw
        if self.fpn is None:
            self.fpn = np.zeros_like(raw)
        w = np.linalg.norm(self.vel[:3, 3]) / .01 + np.degrees(np.linalg.norm(cv2.Rodrigues(self.vel[:3, :3])[0])) / .3
        h = raw - cv2.GaussianBlur(raw, (0, 0), 4) - self.fpn
        self.fpn += self.fpn_rate * min(w, 1.0) * np.clip(h, -self.fpn_clip, self.fpn_clip)
        return raw - self.fpn

    def step(self, depth, raw, duplicate=False):
        """raw: thermal image at the size of depth (counts, or normalised to [0, 1]). Returns dict(pose, ok, quality, keyframe) like DepthOdometry."""
        if duplicate and self.img is not None:
            self.n_dup += 1
            self.held += 1
            return self._out(True, self.max_points, False)
        raw = np.asarray(raw, np.float32)
        img = to_u8(self._clean(raw * 16383 if raw.max() <= 1 else raw), self.floor, blur=self.blur)
        if self.img is None:
            self.img = img
            self._keyframe(img, depth)
            return self._out(True, self.max_points, True)
        ok, inl, prev = False, 0, self.pose
        motion = self.vel
        for _ in range(self.held):                       # frozen or lost frames: the camera kept moving
            motion = motion @ self.vel
        keep = self.pts, self.ids
        for T0 in (prev @ motion, prev):                 # second try: camera did not follow the predicted motion
            self.pts, self.ids = keep
            pose_ok, inl = self._locate(img, depth, T0, prev)
            if pose_ok:
                ok = True
                break
        if not ok:
            self.n_fail += 1
            self.held += 1
            if self.held <= 3 and len(keep[0]) >= self.min_points:      # keep the old image and try the next frame
                self.pts, self.ids = keep
                return self._out(False, 0, False)
            self.pose = prev @ motion                    # really lost: go on with the last velocity, start a new map
            self.kfs.clear()
            self.pts, self.ids = np.zeros((0, 2), np.float32), np.zeros(0, int)
        self.held = 0
        self.img = img
        kf = not ok
        if ok:
            k = self.kfs[-1]
            _, a, b = np.intersect1d(self.ids, k["ids"], return_indices=True)
            flow = np.median(np.linalg.norm(self.pts[a] - k["uv"][b], axis=1)) if len(a) else 1e9
            kf = flow > self.kf_flow or len(a) < self.kf_min_ratio * self.n_at_kf
        if kf:
            self._keyframe(img, depth)
        return self._out(ok, inl, kf)

    def _out(self, ok, inl, kf):
        self.frames.append((len(self.nodes) - 1, np.linalg.inv(self.nodes[-1]["T"]) @ self.pose))
        return {"pose": self.pose.copy(), "ok": ok, "quality": inl / max(1, self.max_points), "keyframe": kf}

    def _locate(self, img, depth, T0, prev):
        """Track the corners into img (starting from pose T0) and solve the pose. Returns ok, inliers."""
        guess = None
        if len(self.ids):
            X = np.array([self.X[i] for i in self.ids])
            Tc = np.linalg.inv(T0)
            Pc = np.linalg.inv(prev)
            a, b = X @ Tc[:3, :3].T + Tc[:3, 3], X @ Pc[:3, :3].T + Pc[:3, 3]
            proj = lambda q: q[:, :2] / np.maximum(q[:, 2:], .05) * [self.K[0, 0], self.K[1, 1]]
            guess = self.pts + np.clip(proj(a) - proj(b), -60, 60)
        self._track(img, guess)
        if len(self.ids) < self.min_points:
            return False, 0
        X = np.array([self.X[i] for i in self.ids])
        d, s = self._depth_at(depth, self.pts)
        T_cw, e = self._solve_pose(np.linalg.inv(T0), X, self.pts.astype(float), d, s)
        good = e < 4
        inl, T = int(good.sum()), np.linalg.inv(T_cw)
        step = np.linalg.inv(prev) @ T
        n = min(self.held + 1, 8)
        ang = np.degrees(np.arccos(np.clip((np.trace(step[:3, :3]) - 1) / 2, -1, 1)))
        if inl < max(self.min_points, .3 * len(good)) or np.linalg.norm(step[:3, 3]) > .15 * n + .1 or ang > 6 * n + 9:
            return False, inl
        self.pose = T
        self.vel = _exp(np.r_[step[:3, 3], cv2.Rodrigues(step[:3, :3])[0][:, 0]] / n)
        self.pts, self.ids = self.pts[good], self.ids[good]
        return True, inl

    # ------------------------------------------------------------------ places seen before
    def _node(self, img, depth):
        """Store the new keyframe, refresh the window poses, look for an old keyframe of the same place."""
        kp, desc = self.sift.detectAndCompute(img, None)
        uv = np.array([k.pt for k in kp]).reshape(-1, 2)
        P = np.zeros((0, 3))
        if len(uv):
            d, _ = self._depth_at(depth, uv)
            ok = np.isfinite(d)
            uv, desc, d = uv[ok], desc[ok], d[ok]
            P = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(self.K).T * d[:, None]
        self.nodes.append(dict(T=self.pose.copy(), P=P, uv=uv, desc=desc, rel=None))
        self._sync()
        self.since_loop += 1
        j = len(self.nodes) - 1
        if not self.loop or self.since_loop < 3 or len(P) < 30:
            return
        pos = np.array([n["T"][:3, 3] for n in self.nodes[:max(0, j - self.window)]]).reshape(-1, 3)
        if not len(pos):
            return
        me = self.nodes[j]
        dist = np.linalg.norm(pos - me["T"][:3, 3], axis=1)
        ang = np.array([np.degrees(np.arccos(np.clip(n["T"][:3, 2] @ me["T"][:3, 2], -1, 1))) for n in self.nodes[:len(pos)]])
        cand = np.flatnonzero((dist < 1.5) & (ang < 40))
        found = []
        for i in cand[np.argsort(dist[cand] + ang[cand] / 30)][:3]:
            m = self._match(self.nodes[i], me)
            if m is not None:
                found.append((int(i), j, *m))
        if found:
            self.loops += found
            self.since_loop, self.n_loops = 0, self.n_loops + 1
            self._optimise()

    def _match(self, a, b):
        """Pose of keyframe b in the frame of keyframe a (T_ab) from SIFT matches, or None."""
        if len(a["P"]) < 30:
            return None
        bf = cv2.BFMatcher(cv2.NORM_L2)
        ab = [m[0] for m in bf.knnMatch(a["desc"], b["desc"], k=2) if len(m) == 2 and m[0].distance < .8 * m[1].distance]
        if len(ab) < self.loop_min_inliers:
            return None
        ia, ib = np.array([m.queryIdx for m in ab]), np.array([m.trainIdx for m in ab])
        ok, rv, tv, inl = cv2.solvePnPRansac(a["P"][ia], b["uv"][ib], self.K, None, iterationsCount=300, reprojectionError=3.0,
                                             confidence=.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < self.loop_min_inliers:
            return None
        inl = inl[:, 0]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cv2.Rodrigues(rv)[0], tv[:, 0]
        # use the depths of both keyframes, so that an error of one of them counts half
        zb = b["P"][ib[inl]][:, 2]
        T_ba, e = self._solve_pose(T, a["P"][ia[inl]], b["uv"][ib[inl]], zb, np.full(len(inl), .05))
        n = int((e < 3).sum())
        T_ab = np.linalg.inv(T_ba)
        if n < self.loop_min_inliers or np.linalg.norm(T_ab[:3, 3]) > 2.5:
            return None
        return T_ab, n

    def _sync(self):
        """Window poses (bundle adjusted) -> nodes and the edges between consecutive nodes."""
        for k, n in zip(reversed(self.kfs), range(len(self.nodes) - 1, -1, -1)):
            self.nodes[n]["T"] = np.linalg.inv(k["T_cw"])
        for n in range(max(1, len(self.nodes) - self.window), len(self.nodes)):
            self.nodes[n]["rel"] = np.linalg.inv(self.nodes[n - 1]["T"]) @ self.nodes[n]["T"]

    def _optimise(self):
        """Pose graph: odometry edges + revisit edges. Moves the whole state."""
        import open3d as o3d
        reg = o3d.pipelines.registration
        pg = reg.PoseGraph()
        for n in self.nodes:
            pg.nodes.append(reg.PoseGraphNode(n["T"]))
        # Open3D order of the 6 parameters: rotation, translation
        info = lambda sr, st: np.diag([1 / np.radians(sr) ** 2] * 3 + [1 / st ** 2] * 3)
        for j in range(1, len(self.nodes)):
            T = self.nodes[j]["rel"]
            pg.edges.append(reg.PoseGraphEdge(j, j - 1, T, info(.25, .008 + .05 * np.linalg.norm(T[:3, 3])), uncertain=False))
        for i, j, T, n in self.loops:
            pg.edges.append(reg.PoseGraphEdge(j, i, T, info(.5, .03 + .05 * np.linalg.norm(T[:3, 3])), uncertain=True))
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
        reg.global_optimization(pg, reg.GlobalOptimizationLevenbergMarquardt(), reg.GlobalOptimizationConvergenceCriteria(),
                                reg.GlobalOptimizationOption(max_correspondence_distance=.1, edge_prune_threshold=.1, reference_node=0))
        new = [np.asarray(n.pose).copy() for n in pg.nodes]
        G0 = self.nodes[0]["T"] @ np.linalg.inv(new[0])
        C = G0 @ new[-1] @ np.linalg.inv(self.nodes[-1]["T"])
        for n, T in zip(self.nodes, new):
            n["T"] = G0 @ T
        # the live window moves rigidly with the newest keyframe
        Ci = np.linalg.inv(C)
        for k in self.kfs:
            k["T_cw"] = k["T_cw"] @ Ci
        for i in self.X:
            self.X[i] = C[:3, :3] @ self.X[i] + C[:3, 3]
        self.pose = C @ self.pose

    def final_trajectory(self):
        """All frames attached to their optimised keyframes (what a SLAM system saves at the end of a run)."""
        return np.array([self.nodes[k]["T"] @ rel for k, rel in self.frames])
