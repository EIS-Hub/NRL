import warnings
from typing import Any, Callable, Optional, Union


import numpy as np
import gymnasium as gym


from gymnasium.wrappers import NormalizeObservation
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# dictionary filter for make env
def dict_filter(source: dict, keys_filter):
    """Return a new dict keeping only keys from keys_filter that exist in source."""
    return {k: source[k] for k in keys_filter if k in source}


def print_env_stats(env, env_id: str = None, training: bool = None, type='Training'):
    """Print a few handy environment fields if they exist."""
    base_env = env.envs[0] if is_vec_env(env) else env
    unwrapped = getattr(base_env, "unwrapped", base_env)

    def _get(attr):
        # Prefer the wrapped env attribute, fall back to unwrapped
        return getattr(base_env, attr, getattr(unwrapped, attr, None))

    stats = {
        "frame_skip": _get("frame_skip"),
        "frametime": _get("frametime"),
        "render_mode": _get("render_mode"),
        "env_id": env_id or getattr(getattr(base_env, "spec", None), "id", None),
        "training": training
            if training is not None
            else getattr(env, "training", getattr(base_env, "training", None)),
    }
    print(f"== {type} Env stats:", {k: v for k, v in stats.items() if v is not None})


### ===   Custom Env load func   === ###
def make_env(env_id, seed:int=0, render_mode:str='rgb_array', **kwargs):
    '''
    A simple function to create an environment and set a seed for reproducibility.
    The function is wrapped with the _init() method so to be compatible when creating DummyVec
    > venv = DummyVecEnv([make_env(seed)])
    '''

    # filter kwargs
    kwargs_filter = dict_filter(kwargs, keys_filter=['frame_skip', 'frametime'])
    def _init():
        # create the environment and set the seed on it
        env = gym.make(env_id, render_mode=render_mode, **kwargs_filter)
        env.reset(seed=seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)

        # wrap on Monitor and VecNormalize
        env = Monitor(env=env)

        return env
    return _init


### Loading environment function
def load_env( env_id        :str    = 'HalfCheetah-v5', 
              path_load     :str    = None,
              render_mode   :str    = None,
              training      :bool   = False,
              seed          :int    = 0,
              **kwargs ):
    '''
    Custom loading function for the gymnasium environments
    -- env_id: the name of the environment
    -- path_load: path of the stored environment from which to load the normalization stats (mean and var)
    -- render_mode: the rendering mode of the environment. Set to rgb_array is you want 
    -- seed: the seed for reproducibility
    -- **kwargs: dictionary with two main keys "frame_skip" and "input_normalization"
    note that if kwargs is not defined, the function will use frame_skip = 2 and input_normalization = True

    --> return: env

    ++ NOTE:this function returns a VECTORIZED ENVIRONMENT wrapped with SB3 DummyVecEnv. This means that the
    environment is used differently that conventional gymansium envs. Check out this: 
    https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html
    Basic usage:
    >> obs = env.reset()
    >> obs, rewards, dones, infos = env.step( action )
    '''

    # make it a vectorized environment!
    env = DummyVecEnv([ make_env(env_id, seed, render_mode, **kwargs )])
    # normalization of inputs
    if 'input_normalization' in kwargs.keys():
        if kwargs['input_normalization'] and (path_load is not None):
            env = VecNormalize.load( path_load, env)
            env.training = training # disable/enable the adjustment of running mean and var
        elif kwargs['input_normalization']:
            env = VecNormalize(env, norm_obs=True)
            env.training = training # disable/enable the adjustment of running mean and var
    env.seed(seed) 
    return env


def sync_vec_normalize(eval_env, train_env):
    condition = not isinstance(train_env, VecNormalize) or not isinstance(eval_env, VecNormalize)
    condition2 = not isinstance(train_env, NormalizeObservation) or not isinstance(eval_env, NormalizeObservation)
        
    if condition and condition2: # NOTE! changed the or to an and
        # raise ValueError("Both envs must be VecNormalize instances")
        pass
    else:
        eval_env.obs_rms = train_env.obs_rms.copy()
        eval_env.ret_rms = train_env.ret_rms.copy()
        eval_env.clip_obs = train_env.clip_obs
        eval_env.clip_reward = train_env.clip_reward
        eval_env.epsilon = train_env.epsilon


def is_vec_env(env):
    # SB3 VecEnv (incl. VecNormalize) exposes num_envs
    return hasattr(env, "num_envs")

def env_reset(env):
    if is_vec_env(env):
        obs = env.reset()  # VecEnv returns np.ndarray (n_envs, obs_dim)
        # Gymnasium VecEnv returns (obs, infos) in newer versions; handle both:
        if isinstance(obs, tuple):  # (obs, infos)
            obs, _ = obs
        return obs[0]  # squeeze single env
    else:
        obs, _ = env.reset()
        return obs

def env_step(env, action):
    if is_vec_env(env):
        # ensure batched action shape (1, act_dim)
        if action.ndim == 1:
            action = action[None, ...]
        out = env.step(action)  # VecEnv: (obs, rewards, dones, infos)
        obs, reward, done, info = out
        return obs[0], float(reward[0]), bool(done[0]), info[0]
    else:
        # Gymnasium single env: (obs, reward, terminated, truncated, info)
        obs, r, term, trunc, info = env.step(action)
        return obs, float(r), bool(term or trunc), info

def sample_action(env):
    if is_vec_env(env):
        # sample one action per env (usually 1)
        return np.stack([env.action_space.sample() for _ in range(env.num_envs)], axis=0)[0]
    else:
        return env.action_space.sample()

def has_input_norm(env):
    #NOTE: this does NOT work with multiple environments in parallel!!
    # TODO: make it work for multiple envs in parallel
    # base = env.envs[0] if hasattr(env, "envs") else env
    return isinstance(env, (VecNormalize, NormalizeObservation))

def get_frame_skip(env):
    """Return the frame_skip attribute if present, otherwise None."""
    base_env = env.envs[0] if is_vec_env(env) else env
    unwrapped = getattr(base_env, "unwrapped", base_env)
    return getattr(base_env, "frame_skip", getattr(unwrapped, "frame_skip", None))


def get_frametime(env):
    """Return the frametime attribute if present, otherwise None."""
    base_env = env.envs[0] if is_vec_env(env) else env
    unwrapped = getattr(base_env, "unwrapped", base_env)
    for attr in ("frametime", "frame_time"):
        val = getattr(base_env, attr, getattr(unwrapped, attr, None))
        if val is not None:
            return val
    return None

def get_env_info(env):
    """Return a dict of a few env settings, dropping entries that are None."""
    info = {
        "input_normalization": has_input_norm(env),
        "frame_skip": get_frame_skip(env),
        "frametime": get_frametime(env),
    }
    return {k: v for k, v in info.items() if v is not None}