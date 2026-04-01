# THIS ENVIRONMENT IS REGISTERED

import os, sys
from typing import Optional
import numpy as np
from gym import spaces

from sofagym.AbstractEnv import AbstractEnv
from sofagym.ServerEnv import ServerEnv
from sofagym.rpc_server import start_scene

from . import MultiFingerMOEScene
from . import MultiFingerMOEToolbox


class MultiFingerMOEEnv:
    path = os.path.dirname(os.path.abspath(__file__))
    metadata = {'render.modes': ['human', 'rgb_array']}

    num_fingers = 3
    dim_state = 4 * num_fingers + 3 + 1 + 3

    DEFAULT_CONFIG = {
        # --- original keys (DO NOT REMOVE) ---
        "scene": "MultiFingerMOE",
        "scene_module_path": __module__.rsplit('.', 1)[0] if '.' in __module__ else __module__,
        "deterministic": True,
        "source": [0, 0, 400],
        "target": [0, 0, 0],
        "goal": False,
        "start_node": None,
        "scale_factor": 10,
        "dt": 0.02,
        "timer_limit": 80,
        "timeout": 50,
        "display_size": (1600, 800),
        "render": 0,
        "save_data": False,
        "save_image": False,
        "save_path": path + "/Results" + "/MultiFingerMOE",
        "planning": False,
        "discrete": False,
        "start_from_history": None,
        "python_version": sys.version,
        "zFar": 4000,
        "time_before_start": 0,
        "seed": None,

        # --- RL ---
        "n_fingers": num_fingers,
        "nb_actions": 2 * num_fingers,
        "dim_state": dim_state,
        "init_states": [0.0] * (2 * num_fingers),
        "target_pos": [0.0, 80.0, 0.0],

        # --- NEW (mst support) ---
        "max_episode_steps": 100,   # ← this is -mst
        "use_server": False,
    }

    def __init__(self, config=None, root=None, use_server: Optional[bool] = None):
        if use_server is not None:
            self.DEFAULT_CONFIG.update({'use_server': use_server})

        self.use_server = self.DEFAULT_CONFIG["use_server"]

        self.env = (
            ServerEnv(self.DEFAULT_CONFIG, config, root=root)
            if self.use_server
            else AbstractEnv(self.DEFAULT_CONFIG, config, root=root)
        )

        # --- mst tracking ---
        self.max_episode_steps = int(self.env.config.get("max_episode_steps", 200))
        self._episode_steps = 0

        # spaces
        n = self.env.config["n_fingers"]
        act_dim = 2 * n
        self.env.action_space = spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)
        self.env.nb_actions = act_dim
        self.nb_actions = str(act_dim)

        high = np.full((self.env.config["dim_state"],), np.finfo(np.float32).max, dtype=np.float32)
        self.env.observation_space = spaces.Box(-high, high, dtype=np.float32)

        self.env.config["mode"] = "simu and visu" if self.env.config["render"] else "simu"

        if self.env.root is None and not self.use_server:
            self.env.init_root()

    def __getattr__(self, name):
        return getattr(self.env, name)

    # --------------------
    # GYM API
    # --------------------

    def reset(self):
        self._episode_steps = 0
        self.env.reset()

        if self.use_server:
            obs = start_scene(self.env.config, self.nb_actions)
            return np.array(obs['observation'], dtype=np.float32)
        else:
            return np.array(self.env._getState(self.env.root), dtype=np.float32)

    def step(self, action):
        self._episode_steps += 1

        obs, reward, done, info = self.env.step(action)

        if info is None:
            info = {}

        terminated = False
        truncated = False

        # ---------------------------
        # SUCCESS TERMINATION
        # ---------------------------
        success = False
        try:
            reward_node = getattr(self.env.root, "Reward", None)
            if reward_node is not None:
                success = reward_node.hold_counter >= reward_node.hold_steps
        except Exception:
            success = False

        if success:
            terminated = True
            done = True
            info["is_success"] = True
        else:
            info["is_success"] = False

        # ---------------------------
        # FAILURE / ENV TERMINATION
        # ---------------------------
        if done and not success:
            terminated = True

        # ---------------------------
        # TIME LIMIT (mst)
        # ---------------------------
        if self._episode_steps >= self.max_episode_steps:
            truncated = True
            terminated = False
            done = True
            info["TimeLimit.truncated"] = True

        info["terminated"] = terminated
        info["truncated"] = truncated
        info["episode_steps"] = self._episode_steps

        return obs, reward, done, info


    def render(self, mode="human"):
        try:
            return self.env.render(mode)
        except Exception:
            return None
