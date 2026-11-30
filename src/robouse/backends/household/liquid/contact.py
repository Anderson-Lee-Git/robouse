"""Mesh-contact queries, finite-capacity absorption and explicit sleep (household liquid contract 1.0.0; unchanged
from the RoboCasa contract 0.4.3 semantics).

Absorption transfers resolved liquid particles to a separately accounted reservoir.
It is a contact/capacity abstraction, not a textile capillarity or evaporation model.
"""

from __future__ import annotations

import numpy as np


def triangle_distance(tri, points):
    """Distance to each corresponding triangle: plane projection or nearest edge."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, points - a

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    d00, d01, d11 = dot(ab, ab), dot(ab, ac), dot(ac, ac)
    d20, d21 = dot(ap, ab), dot(ap, ac)
    denom = d00 * d11 - d01 * d01
    valid = denom > 1e-30
    u = (d11 * d20 - d01 * d21) / np.where(valid, denom, 1)
    v = (d00 * d21 - d01 * d20) / np.where(valid, denom, 1)
    projection = a + u[:, None] * ab + v[:, None] * ac
    interior = valid & (u >= 0) & (v >= 0) & (u + v <= 1)
    dist = np.where(interior, np.linalg.norm(points - projection, axis=1), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        t = np.clip(dot(points - start, edge) / np.maximum(dot(edge, edge), 1e-30), 0, 1)
        dist = np.minimum(dist, np.linalg.norm(points - start - t[:, None] * edge, axis=1))
    return dist


class MeshContact:
    """Exact point-to-triangle distances after a conservative KD-tree broad phase.

    The mesh and query poses share the boundary body's frame. Hollow containers
    remain hollow; a bounding box or convex hull never stands in for their mesh.
    """

    def __init__(self, vertices, faces):
        from scipy.spatial import cKDTree

        self.tri = np.asarray(vertices, float)[np.asarray(faces, int)]
        if not len(self.tri) or not np.isfinite(self.tri).all():
            raise ValueError("contact mesh must contain finite triangles")
        centres = self.tri.mean(1)
        self.radius = float(np.linalg.norm(self.tri - centres[:, None, :], axis=2).max())
        self.tree = cKDTree(centres)
        self.lo = self.tri.min(axis=(0, 1))
        self.hi = self.tri.max(axis=(0, 1))

    def within(self, points, pos, rotation, distance):
        if distance < 0 or not np.isfinite(distance):
            raise ValueError("contact distance must be finite and nonnegative")
        x = (np.asarray(points, float) - np.asarray(pos)) @ np.asarray(rotation)
        if not np.isfinite(x).all():
            raise FloatingPointError("nonfinite liquid in contact query")
        result = np.zeros(len(x), bool)
        ids = np.flatnonzero(np.all((x >= self.lo - distance) & (x <= self.hi + distance), axis=1))
        # Chunking limits allocations for detailed meshes and large wet areas.
        for start in range(0, len(ids), 128):
            ix = ids[start : start + 128]
            candidates = self.tree.query_ball_point(x[ix], self.radius + distance + 1e-12)
            counts = np.asarray([len(c) for c in candidates])
            if not counts.sum():
                continue
            rows = np.repeat(ix, counts)
            tris = self.tri[np.concatenate(candidates).astype(int)]
            hit = triangle_distance(tris, x[rows]) <= distance + 1e-12
            result[rows[hit]] = True
        return result


class Absorber:
    """Absorbs only particles touching its mesh, up to capacity; no remote clearing."""

    def __init__(self, name, mesh, capacity_ml, contact_m):
        if not np.isfinite([capacity_ml, contact_m]).all() or capacity_ml <= 0 or contact_m < 0:
            raise ValueError("absorber needs a positive finite capacity and nonnegative contact distance")
        self.name, self.mesh = name, mesh
        self.capacity_ml, self.contact_m = float(capacity_ml), float(contact_m)
        self.reset()

    def reset(self):
        self.particles = 0
        self.contacts = 0

    def update(self, fluid, pos, rotation):
        ml = fluid.mat.particle_volume * 1e6
        remaining = int(np.floor(self.capacity_ml / ml + 1e-9)) - self.particles
        if remaining <= 0:
            return 0
        ids = np.flatnonzero(fluid.free_mask)
        hit = self.mesh.within(fluid.positions()[ids], pos, rotation, self.contact_m)
        chosen = ids[hit][:remaining]
        if len(chosen):
            fluid.absorb(chosen, self.name)
            self.particles += len(chosen)
            self.contacts += 1
        return len(chosen)

    def update_poses(self, fluid, poses):
        """Uptake at the boundary poses {name: (pos, R, ...)}; the coupling and substep paths call this."""
        pos, rotation = poses[self.name][:2]
        return self.update(fluid, pos, rotation)

    def pose_names(self):
        return (self.name,)

    def report(self, particle_volume):
        return {
            "absorbed_ml": self.particles * particle_volume * 1e6,
            "capacity_ml": self.capacity_ml,
            "contact_updates": self.contacts,
        }


class PuddleSleep:
    """Explicit, deterministic freeze-until-disturbed approximation for initial puddles.

    It wakes permanently when a moving boundary touches the liquid's neighbourhood.
    No automatic re-freezing masks continuing flow. Frozen states must be authored
    as resting supported puddles, never as airborne particles or container fills.
    """

    def __init__(self, meshes, poses, spacing, motion_m=1e-6):
        self.meshes = meshes
        self.initial = {k: (p.copy(), R.copy()) for k, (p, R) in poses.items()}
        self.spacing, self.motion_m = spacing, motion_m
        self.reset()

    def reset(self):
        self.sleeping = True
        self.wake_time = None
        self.wake_body = None

    def _limit(self):
        return self.motion_m

    def _movement(self, name, pos, R):
        """Translation plus extent x rotation of a boundary since its rest pose (the wake measure)."""
        p0, R0 = self.initial[name]
        extent = max(np.linalg.norm(self.meshes[name].hi), np.linalg.norm(self.meshes[name].lo))
        return float(np.linalg.norm(pos - p0) + extent * np.linalg.norm(R - R0))

    def update(self, fluid, poses):
        if not self.sleeping:
            return
        for name, (pos, R) in poses.items():
            if self._movement(name, pos, R) <= self._limit():
                continue
            if self.meshes[name].within(fluid.positions()[fluid.free_mask], pos, R, 2 * self.spacing).any():
                self.sleeping = False
                self.wake_time, self.wake_body = fluid.time, name
                return


class ContainerSleep(PuddleSleep):
    """Opt-in initial rest for an entirely contained fill; permanent wake on motion.

    Moving any owning container wakes the solver even when the wall is farther
    than the contact band from the liquid. Other nearby moving boundaries also
    wake it. This does not freeze a spill or re-freeze an active pour.
    """

    def __init__(self, meshes, poses, spacing, owners, motion_m=1e-5, settle_m=None):
        super().__init__(meshes, poses, spacing, motion_m)
        self.owners = frozenset(owners)
        if not self.owners or not self.owners <= set(poses):
            raise ValueError("container sleep requires known owning containers")
        # sleep containers_after_reset: through the reset settling the wake limit is settle_m, then end_settling()
        # carries the frozen particles with their containers and takes the rest poses there
        self.settle_m = settle_m
        self.settling = settle_m is not None
        self.settle_motion_m = 0.0  # the largest boundary movement seen while settling

    def _limit(self):
        return self.settle_m if self.settling else self.motion_m

    def update(self, fluid, poses):
        if not self.sleeping:
            return
        for name in self.owners:
            pos, R = poses[name]
            movement = self._movement(name, pos, R)
            if self.settling:
                self.settle_motion_m = max(self.settle_motion_m, movement)
            if movement > self._limit():
                self.sleeping = False
                self.wake_time, self.wake_body = fluid.time, name
                return
        super().update(fluid, poses)

    def end_settling(self, fluid, poses, owner_of):
        """End of the reset settling: move each still-frozen particle rigidly with its owning container from the rest
        pose to `poses` ({name: (pos, R)}), then take `poses` as the rest poses. `owner_of` names each particle's
        container (as labelled when the sleep was armed). A liquid woken while settling is left as it is."""
        if not self.settling:
            return
        self.settling = False
        if not self.sleeping:
            return
        x = fluid.positions()
        free = fluid.free_mask
        for name in self.owners:
            p0, R0 = self.initial[name]
            p1, R1 = poses[name]
            ids = np.flatnonzero((owner_of == name) & free)
            if len(ids):
                local = (x[ids].astype(np.float64) - p0) @ R0
                x[ids] = local @ np.asarray(R1).T + p1
        self.initial = {k: (np.array(p, float), np.array(R, float)) for k, (p, R) in poses.items()}
