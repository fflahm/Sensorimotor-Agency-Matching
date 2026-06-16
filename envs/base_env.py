from abc import ABC, abstractmethod
import numpy as np
from envs import FEEDBACK_REGISTRY

class BaseEnv(ABC):
    def _validate_obs(self, obs):
        if not isinstance(obs, np.ndarray):
            raise TypeError("obs must be np.ndarray")
        if obs.dtype != np.uint8:
            raise TypeError("obs must be uint8")
        if obs.ndim != 3:
            raise ValueError("obs must be 3D image")

    def _validate_state(self, state):
        if not isinstance(state, dict):
            raise TypeError("state must be dict")
        if "feedback" not in state:
            raise KeyError("state must contain 'feedback'")
        if state["feedback"] not in FEEDBACK_REGISTRY:
            raise ValueError("feedback type not registered")
        if "done" not in state:
            raise KeyError("state must contain 'done'")
        if not isinstance(state["done"], bool):
            raise TypeError("'done' must be bool")

    def _validate_params(self, params):
        required_keys = [
            "env_name",
            "scene_name",
            "player_name",
            "agents",
            "player_action_space_text",
            "full_action_space_text",
        ]
        for k in required_keys:
            if k not in params:
                raise KeyError(f"Missing key in parameters: {k}")

        for name, info in params["agents"].items():
            if "desc" not in info:
                raise KeyError(f"Agent {name} missing 'desc'")
            
    def reset(self):
        obs, state = self._reset()
        self._validate_obs(obs)
        self._validate_state(state)
        return obs, state

    def step(self, action):
        """
        action: dict
        {
            "agent_0": act_agent,
            ...
        }
        """
        obs, state = self._step(action)
        self._validate_obs(obs)
        self._validate_state(state)
        return obs, state

    def get_parameters(self):
        params = self._get_parameters()
        self._validate_params(params)
        return params

    @abstractmethod
    def _reset(self):
        pass

    @abstractmethod
    def _step(self, action):
        pass

    @abstractmethod
    def _get_parameters(self):
        pass

    def close(self):
        return