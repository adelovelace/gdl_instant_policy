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
                    if not obj.is_collidable() or obj.get_name() in self.exclude:
                        continue
                except Exception:
                    continue
                self._shapes.append(obj)
        except Exception:
            self._shapes = []
        return len(self._shapes)

    def reset(self) -> None:
        self.arm_steps = 0
        self.gripper_steps = 0
        self.steps = 0
        self.arm_objects: Dict[str, int] = {}

    def step(self) -> None:
        """Sample collisions for the current simulator state."""
        if not self.available or not self._shapes:
            return
        self.steps += 1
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

    def summary(self) -> Dict[str, float]:
        steps = max(1, self.steps)
        return {
            "arm_collision_steps": self.arm_steps,
            "arm_collision_rate": self.arm_steps / steps,
            "gripper_contact_steps": self.gripper_steps,
            "gripper_contact_rate": self.gripper_steps / steps,
            "steps_sampled": self.steps,
            "arm_collision_objects": dict(
                sorted(self.arm_objects.items(), key=lambda kv: -kv[1])[:5]),
        }
