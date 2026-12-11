"""Procedural scenes for pseudo-demonstration generation.

**Deviation from the paper, stated plainly.** The authors build pseudo-
demonstrations around meshes from a large object dataset. No such dataset was
available here, so scenes are assembled from trimesh primitives (boxes,
cylinders, spheres) with randomised size, pose and clutter. That trades object
realism for full control over geometry - which is what Extension B needs
anyway, since a collision checker is only as meaningful as the collision
geometry it is given.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import trimesh


@dataclass
class Scene:
    """A set of posed meshes plus the sampled point cloud they produce."""

    meshes: List[trimesh.Trimesh] = field(default_factory=list)
    names: List[str] = field(default_factory=list)

    def point_cloud(self, num_points: int = 2048,
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Surface samples over all meshes, proportional to area.

        Area weighting matters: sampling each object equally would make a small
        knob as densely represented as the table it sits on.
        """
        rng = rng or np.random.default_rng()
        if not self.meshes:
            return np.zeros((num_points, 3), dtype=np.float32)
        areas = np.array([max(m.area, 1e-9) for m in self.meshes])
        share = (areas / areas.sum() * num_points).astype(int)
        share[-1] += num_points - share.sum()
        clouds = []
        for mesh, n in zip(self.meshes, share):
            if n <= 0:
                continue
            pts, _ = trimesh.sample.sample_surface(mesh, n)
            clouds.append(np.asarray(pts))
        out = np.concatenate(clouds, axis=0) if clouds else np.zeros((num_points, 3))
        return out.astype(np.float32)

    def collision_manager(self) -> "trimesh.collision.CollisionManager":
        cm = trimesh.collision.CollisionManager()
        for name, mesh in zip(self.names, self.meshes):
            cm.add_object(name, mesh)
        return cm


def random_scene(
    rng: np.random.Generator,
    num_objects: int = 3,
    workspace: Tuple[float, float] = (0.4, 0.4),
    with_table: bool = True,
) -> Scene:
    """A table plus a few randomly posed primitives."""
    scene = Scene()
    if with_table:
        table = trimesh.creation.box(extents=(workspace[0] * 2, workspace[1] * 2, 0.02))
        table.apply_translation([0.0, 0.0, -0.01])
        scene.meshes.append(table)
        scene.names.append("table")

    for i in range(num_objects):
        kind = rng.integers(0, 3)
        if kind == 0:
            size = rng.uniform(0.03, 0.09, size=3)
            mesh = trimesh.creation.box(extents=size)
            h = size[2] / 2
        elif kind == 1:
            r, hgt = rng.uniform(0.015, 0.04), rng.uniform(0.05, 0.14)
            mesh = trimesh.creation.cylinder(radius=r, height=hgt, sections=16)
            h = hgt / 2
        else:
            r = rng.uniform(0.02, 0.05)
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=r)
            h = r
        angle = rng.uniform(0, 2 * np.pi)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 0, 1]))
        mesh.apply_translation([
            rng.uniform(-workspace[0] * 0.6, workspace[0] * 0.6),
            rng.uniform(-workspace[1] * 0.6, workspace[1] * 0.6),
            h,
        ])
        scene.meshes.append(mesh)
        scene.names.append(f"obj_{i}")
    return scene
