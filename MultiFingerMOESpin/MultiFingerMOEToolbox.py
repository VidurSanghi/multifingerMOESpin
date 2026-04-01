# MultiFingerMOEToolbox.py  — UPDATED (twist-on-ground + logging)

# MultiFingerMOEToolbox.py  — UPDATED for twist-on-ground + logging

import sys
from typing import List, Tuple, Optional
import numpy as np
import Sofa
import Sofa.Core
import SofaRuntime
from splib3.animation.animate import Animation

sys.path.insert(0, __file__.rsplit("/", 2)[0])
sys.path.insert(0, __file__.rsplit("/", 1)[0])
SofaRuntime.importPlugin("Sofa.Component")

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def _get_cable_lengths(cables) -> List[float]:
    out = []
    for c in cables:
        try:
            v = c.CableConstraint.cableLength.value
            if isinstance(v, (list, tuple, np.ndarray)):
                out.append(float(v[0]))
            else:
                out.append(float(v))
        except Exception:
            out.append(0.0)
    return out

def _infer_finger_spans(cables: List, cables_per_finger: int = 4) -> List[Tuple[int, int]]:
    n = len(cables) // cables_per_finger
    return [(i * cables_per_finger, (i + 1) * cables_per_finger) for i in range(n)]

def _cube_positions(rootNode) -> Optional[np.ndarray]:
    try:
        cube = getattr(rootNode, "Cube")
        mo = getattr(cube, "mstate")
        arr = np.asarray(mo.position.value, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        cols = min(arr.shape[1], 3)
        xyz = arr[:, :cols]
        if xyz.shape[1] < 3:
            pad = np.zeros((xyz.shape[0], 3 - xyz.shape[1]), dtype=float)
            xyz = np.concatenate([xyz, pad], axis=1)
        return xyz
    except Exception:
        return None

def _cube_center(rootNode) -> Optional[np.ndarray]:
    xyz = _cube_positions(rootNode)
    if xyz is None or xyz.size == 0:
        return None
    return np.mean(xyz, axis=0)

def _cube_yaw_angle(rootNode) -> float:
    try:
        cube = getattr(rootNode, "Cube")
        mo = getattr(cube, "mstate")
        pos = np.asarray(mo.position.value, dtype=float)[:, :3]
        center = pos.mean(axis=0)
        centered = pos - center
        xz = centered[:, [0, 2]]
        cov = np.cov(xz.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, np.argmax(eigvals)]
        angle = np.arctan2(principal[1], principal[0])
        return float(angle)
    except Exception:
        return 0.0

def _aabb_from_mechanical_object(mo):
    pos = np.asarray(mo.position.value, dtype=np.float32)
    if pos.ndim == 1:
        pos = pos.reshape(1, -1)
    pos = pos[:, :3]
    return pos.min(axis=0), pos.max(axis=0)

def _closest_point_on_aabb(p, aabb_min, aabb_max):
    return np.minimum(np.maximum(p, aabb_min), aabb_max)

def _finger_extremum_distance(rootNode, cube_center):
    min_dist = float("inf")
    contact_count = 0
    contact_thresh = 5.0
    modeling = rootNode.Modeling
    dists = []

    for child in modeling.children:
        if not child.name.value.startswith("finger"):
            continue
        try:
            mo = child.finger.dofs
            aabb_min, aabb_max = _aabb_from_mechanical_object(mo)
            cp = _closest_point_on_aabb(cube_center, aabb_min, aabb_max)
            d = np.linalg.norm(cp - cube_center)
            dists.append(d)
            min_dist = min(min_dist, d)
            if d < contact_thresh:
                contact_count += 1
        except Exception:
            continue
    return min_dist, contact_count, dists

# ------------------------------------------------------------
# ACTIONS
# ------------------------------------------------------------
class ApplyAction(Sofa.Core.Controller):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.root = kwargs["root"]
        self.cables: List = kwargs["cables"]
        self.max_force = float(kwargs.get("max_force", 16000.0))
        spans = getattr(self.root, "finger_cable_spans", None)
        if not spans:
            spans = _infer_finger_spans(self.cables, cables_per_finger=4)
        self.spans: List[Tuple[int, int]] = spans
        self.n_fingers = len(self.spans)
        self.current_forces = [0.0] * len(self.cables)
        self.beta_per_rl_step = 0.15
        self.N_updates_per_rl = 21*0.01/self.root.dt.value
        self.alpha = 1.0 - (1.0 - self.beta_per_rl_step) ** (1.0 / self.N_updates_per_rl)
        self.counter=0

    def compute_action(self, action) -> List[float]:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.size != 2 * self.n_fingers:
            raise ValueError(f"ApplyAction: expected action size 2*n_fingers ({2*self.n_fingers}), got {a.size}")
        forces = []
        for i in range(self.n_fingers):
            a0, a1 = float(a[2 * i]), float(a[2 * i + 1])
            forces.extend([+a0*self.max_force, -a0*self.max_force, +a1*self.max_force, -a1*self.max_force])
        out = [float(np.clip(f, -self.max_force, self.max_force)) for f in forces]
        return out

    def apply_action(self, forces: List[float]):
        self.counter+=1
        smoothed = []
        for i, f_cmd in enumerate(forces):
            f_prev = self.current_forces[i]
            f = (1.0 - self.alpha) * f_prev + self.alpha * f_cmd
            smoothed.append(f)
            self.current_forces[i] = f
        for cable, force in zip(self.cables, smoothed):
            cable.CableConstraint.value = [float(force)]

    def reset(self):
        self.current_forces = [0.0] * len(self.cables)
        try:
            for cable in self.cables:
                cable.CableConstraint.value = [0.0]
        except Exception:
            pass

# ------------------------------------------------------------
# REWARD
# ------------------------------------------------------------
class RewardShaper(Sofa.Core.Controller):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rootNode = kwargs["rootNode"]
        self.target_twist = float(kwargs.get("target_twist", 0.5))
        self.hold_steps = int(kwargs.get("hold_steps", 3))
        self.hold_counter = 0
        self.init_yaw = None
        self.prev_dist = None
        self.prev_yaw = None
        self.init_height = None

    def reset(self):
        self.hold_counter = 0
        self.prev_dist = None
        self.prev_yaw = None
        self.init_yaw = None
        c = _cube_center(self.rootNode)
        if c is not None:
            self.init_height = float(c[1])
        else:
            self.init_height = 0.0

    def update(self, goal=None):
        pass

    def getReward(self):
        c = _cube_center(self.rootNode)
        if c is None:
            return 0.0, float("inf"), [0.0,0.0,0.0], False
        cube = np.asarray(c, dtype=np.float32)
        current_yaw = _cube_yaw_angle(self.rootNode)

        if self.init_yaw is None:
            self.init_yaw = current_yaw
            self.prev_yaw = current_yaw
        twist_amount = abs(current_yaw - self.init_yaw)
        twist_step = abs(current_yaw - self.prev_yaw)
        lift = max(0.0, cube[1] - self.init_height)

        # -----------------------------
        # FINGER DISTANCE / CONTACT
        # -----------------------------
        n_fingers = len(self.rootNode.finger_cable_spans)
        d, contacts, fdists = _finger_extremum_distance(self.rootNode, cube)
        r_fd = -np.mean(fdists)/50.0
        r_contact = contacts/max(1, n_fingers)

        # -----------------------------
        # REACH (approach cube)
        # -----------------------------
        r_reach = 0.0
        if self.prev_dist is not None:
            r_reach = (self.prev_dist - d)/5.0
        r_reach = np.clip(r_reach, -1.0,1.0)

        # -----------------------------
        # LIFT PENALTY
        # -----------------------------
        r_lift = -50.0*lift  # Strong penalty

        # -----------------------------
        # TWIST-ON-GROUND ONLY
        # -----------------------------
        r_twist = 0.0
        ground_threshold = 2.0
        if contacts >= 2 and abs(cube[1] - self.init_height) < ground_threshold:
            r_twist = np.clip(twist_step * 15.0, 0.0, 1.0)

        # -----------------------------
        # SUCCESS
        # -----------------------------
        done = False
        success = False
        if twist_amount >= self.target_twist and contacts >= 2 and abs(cube[1]-self.init_height)<ground_threshold:
            self.hold_counter += 1
            if self.hold_counter >= self.hold_steps:
                success = True
                done = True
        else:
            self.hold_counter = 0

        # -----------------------------
        # FAILURE
        # -----------------------------
        r_fail = 0.0
        if np.mean(fdists) > 125:
            r_fail = -3.0
            done = True

        # -----------------------------
        # TOTAL
        # -----------------------------
        w_reach, w_contact, w_twist, w_fd, w_lift = 0.3, 0.4, 0.5, 0.2, 1.0
        r = (w_reach*r_reach + w_contact*r_contact + w_twist*r_twist + w_fd*r_fd + w_lift*r_lift + (3.0 if success else 0.0) + r_fail)

        self.prev_dist = d
        self.prev_yaw = current_yaw

        # -----------------------------
        # LOGGING
        # -----------------------------
        logger = getattr(self.rootNode, "logger", None)
        if logger is not None:
            logger.record("custom/yaw", float(current_yaw))
            logger.record("custom/twist_total", float(twist_amount))
            logger.record("custom/twist_step", float(twist_step))
            logger.record("custom/contacts", float(contacts))
            logger.record("custom/lift", float(lift))
            logger.record("custom/cube_height", float(cube[1]))

        return float(r), float(d), [0.0,0.0,0.0], bool(done)



def getReward(rootNode):
    if hasattr(rootNode, "Reward"):
        reward, dist, _, done = rootNode.Reward.getReward()
        return bool(done), float(reward)
    return False, 0.0


def getPos(rootNode):
    c = _cube_center(rootNode)
    if c is None:
        return [0.0, 0.0, 0.0]
    return [float(c[0]), float(c[1]), float(c[2])]


def setPos(rootNode, pos):
    pass


def action_to_command(action, root, nb_steps):
    return root.ApplyAction.compute_action(action)


def startCmd(root, action, duration):
    root.ApplyAction.counter = 0
    forces = root.ApplyAction.compute_action(action)

    def executeAnimation(root, forces, factor):
        root.ApplyAction.apply_action(forces)

    root.AnimationManager.addAnimation(
        Animation(
            onUpdate=executeAnimation,
            params={"root": root, "forces": forces},
            duration=duration,
            mode="once",
        )
    )


def reset(rootNode):
    if hasattr(rootNode, "ApplyAction"):
        rootNode.ApplyAction.reset()
    if hasattr(rootNode, "Reward"):
        rootNode.Reward.reset()


def update(rootNode, goal=None):
    if hasattr(rootNode, "Reward"):
        rootNode.Reward.update(goal=goal)