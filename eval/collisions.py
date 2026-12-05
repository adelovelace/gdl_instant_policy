"""Collision tracking during evaluation rollouts.

**This is what tests Extension B's actual claim.** The generator statistics
(13.8% -> 1.5% colliding trajectories) show the *data* is cleaner; they say
nothing about whether a policy trained on it collides less when executing. A
policy could barrel through objects and still score well on tasks tolerant of
contact, so success rate alone cannot support the claim.

Two signals, kept separate because they mean different things:

  arm collisions      the robot's arm hitting a task object. Almost always a
                      path-planning failure - this is the number Extension B
                      should reduce.
  gripper contacts    the gripper touching a task object. Expected and
                      desirable during a grasp, so it is reported but never
                      treated as an error.

`check_collision()` with no argument is useless here: it returns True at reset
because it includes the robot's own links and the table. Checks are therefore
made against each task shape individually.
"""

from typing import Dict, List, Optional


class CollisionTracker:
    """Counts arm/gripper collisions against task objects across an episode."""

    def __init__(self, env, exclude_names: Optional[List[str]] = None) -> None:
        self._robot = getattr(env, "_robot", None)
        self._scene = getattr(env, "_scene", None)
        self.exclude = set(exclude_names or [])
        self.available = self._robot is not None and self._scene is not None
        self._shapes: List = []
        self._radii: List[float] = []
        self.reset()

    def refresh_objects(self) -> int:
        """Re-read the task's shapes. Must run after every task.reset(), since
        a new episode rebuilds the scene and old handles go stale."""
        self._shapes = []
        if not self.available:
            return 0
        try:
            from pyrep.objects.shape import Shape

            base = self._scene.task.get_base()
            for obj in base.get_objects_in_tree(exclude_base=False):
                if not isinstance(obj, Shape):
                    continue
                try:
                    if obj.get_name() in self.exclude:
                        continue
                except Exception:
                    continue
                # Do NOT filter on is_collidable(). RLBench leaves that flag
                # off on its task shapes - measured: all three push_button
                # shapes report collidable=0 - so requiring it excluded every
                # object and made every collision metric structurally zero no
                # matter how the policy behaved.
                #
                # CoppeliaSim's collision queries only report hits for shapes
                # whose collidable flag is set, so it is set here. That flag
                # governs collision *detection*; dynamics response is the
                # separate "respondable" property, which is untouched - so
                # enabling it instruments the scene without altering the
                # physics being measured. Handles are rebuilt on every reset,
                # which is why this runs from refresh_objects().
                try:
                    obj.set_collidable(True)
                except Exception:
                    pass
                self._shapes.append(obj)
        except Exception:
            self._shapes = []
        # Cache each shape's radius once. Shapes move between steps so their
        # positions must be re-read, but their size does not change, and
        # get_bounding_box is a simulator round-trip worth paying only once.
        self._radii = []
        for obj in self._shapes:
            r = 0.0
            try:
                bb = obj.get_bounding_box()  # [xmin,xmax,ymin,ymax,zmin,zmax]
                import numpy as _np

                half = _np.array([bb[1] - bb[0], bb[3] - bb[2], bb[5] - bb[4]]) / 2.0
                r = float(_np.linalg.norm(half))
            except Exception:
                r = 0.0
            self._radii.append(r)
        return len(self._shapes)

    def reset(self) -> None:
        self.arm_steps = 0
        self.gripper_steps = 0
        self.steps = 0
        self.arm_objects: Dict[str, int] = {}
        # Progress metric. Binary task success is all-or-nothing, so when a
        # policy approaches the right object but never completes the task,
        # every variant scores 0 and the comparison carries no information.
        # The closest the gripper ever gets to a task object is a graded signal
        # that separates "moved toward the object" from "wandered off", which
        # is what distinguishes the variants at this training budget.
        self.min_distance = float("inf")
        self.closest_object = None

    def step(self) -> None:
        """Sample collisions for the current simulator state."""
        if not self.available or not self._shapes:
            return
        self.steps += 1
        self._sample_distance()
        arm_hit = False
        grip_hit = False
        for obj in self._shapes:
            try:
                if self._robot.arm.check_collision(obj):
                    arm_hit = True
                    name = obj.get_name()
                    self.arm_objects[name] = self.arm_objects.get(name, 0) + 1
                if not grip_hit and self._robot.gripper.check_collision(obj):
                    grip_hit = True
            except Exception:
                # A handle can go stale mid-episode if the task removes an
                # object; skip it rather than abort the rollout.
                continue
        self.arm_steps += int(arm_hit)
        self.gripper_steps += int(grip_hit)

    def _sample_distance(self) -> None:
        """Track the closest gripper-to-object approach seen so far.

        Centre-to-centre distance minus the object's cached radius: a coarse
        surface distance. PyRep's exact `check_distance` was tried first and
        abandoned - it is a full mesh computation costing seconds per call, and
        it turned a 3-rollout smoke test into 49 minutes (measured). This form
        is a handful of cheap position reads and is accurate enough for its
        only job: separating "approached the object" from "wandered off".
        """
        grip = getattr(self._robot, "gripper", None)
        if grip is None:
            return
        import numpy as _np

        try:
            gp = _np.asarray(grip.get_position())
        except Exception:
            return
        for obj, radius in zip(self._shapes, getattr(self, "_radii", [])):
            try:
                d = float(_np.linalg.norm(gp - _np.asarray(obj.get_position())))
            except Exception:
                continue
            d = max(0.0, d - radius)
            if d < self.min_distance:
                self.min_distance = d
                try:
                    self.closest_object = obj.get_name()
                except Exception:
                    self.closest_object = None

    def summary(self) -> Dict[str, float]:
        steps = max(1, self.steps)
        return {
            "arm_collision_steps": self.arm_steps,
            "arm_collision_rate": self.arm_steps / steps,
            "gripper_contact_steps": self.gripper_steps,
            "gripper_contact_rate": self.gripper_steps / steps,
            "min_distance": (None if self.min_distance == float("inf")
                             else self.min_distance),
            "closest_object": self.closest_object,
            "steps_sampled": self.steps,
            "arm_collision_objects": dict(
                sorted(self.arm_objects.items(), key=lambda kv: -kv[1])[:5]),
        }
