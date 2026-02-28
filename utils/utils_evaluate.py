import sys, os, time
path = os.getcwd()
sys.path.append( os.path.abspath(os.path.join(path, os.pardir)) )

import warnings
from typing import Any, Callable, Optional, Union
import torch
import numpy as np
import gymnasium as gym
from utils.utils_environment import env_step, env_reset, sample_action
from models.ANN_models import RNN, MLP
from stable_baselines3.common import type_aliases
from stable_baselines3.common.vec_env import (
    DummyVecEnv, VecEnv, VecMonitor, VecNormalize, 
    is_vecenv_wrapped, VecVideoRecorder
)

########################################
### ===   Custom Evaluate func   === ###
########################################

def evaluate_policy_masked(
    model: "type_aliases.PolicyPredictor",
    env: Union[gym.Env, VecEnv],
    n_eval_episodes: int = 10,
    deterministic: bool = True,
    render: bool = False,
    callback: Optional[Callable[[dict[str, Any], dict[str, Any]], None]] = None,
    reward_threshold: Optional[float] = None,
    return_episode_rewards: bool = False,
    return_agent_monitor : bool = False,
    return_episode_length : bool = False,
    warn: bool = True,
    max_steps = 1000,
    rram_noise : bool = False,
) -> Union[tuple[float, float], tuple[list[float], list[int]]]:

    is_monitor_wrapped = False
    # Avoid circular import
    from stable_baselines3.common.monitor import Monitor

    if not isinstance(env, VecEnv):
        env = DummyVecEnv([lambda: env])  # type: ignore[list-item, return-value]

    is_monitor_wrapped = is_vecenv_wrapped(env, VecMonitor) or env.env_is_wrapped(Monitor)[0]

    # disable training mode
    env.training = False

    if not is_monitor_wrapped and warn:
        warnings.warn(
            "Evaluation environment is not wrapped with a ``Monitor`` wrapper. "
            "This may result in reporting modified episode lengths and rewards, if other wrappers happen to modify these. "
            "Consider wrapping environment first with ``Monitor`` wrapper.",
            UserWarning,
        )

    n_envs = env.num_envs
    episode_rewards = []
    episode_lengths = []

    episode_counts = np.zeros(n_envs, dtype="int")
    # Divides episodes among different sub environments in the vector as evenly as possible
    episode_count_targets = np.array([(n_eval_episodes + i) // n_envs for i in range(n_envs)], dtype="int")

    current_rewards = np.zeros(n_envs)
    current_lengths = np.zeros(n_envs, dtype="int")
    observations = env.reset()
    states = None
    episode_starts = np.zeros((env.num_envs,), dtype=bool)

    # initialize monitors
    monitor_collection = {}
    agent_monitor = reset_monitor()
    agent_monitor_case = reset_monitor()

    # reset model's weights (for RRAM testing)
    if rram_noise:
        # store the original weight into a dict
        if hasattr(model, 'update_original_weights'): model.update_original_weights()
        # apply RRAM noise
        if hasattr( model, 'inject_RRAM_noise'): model.inject_RRAM_noise()

    while (episode_counts < episode_count_targets).any():

        with torch.no_grad():

            if return_agent_monitor: # TODO: modeify the logic of model.predict to avoid this double forward pass gated by the flag (just return None as state when not needed)
                actions, states, agent_monitor_t = model.predict(
                    observation = observations,
                    state = states,
                    episode_start = episode_starts,
                    deterministic = deterministic,
                    record_states = True
                ) 
                # append agent_state to the monitor
                agent_monitor_case = extract_agent_monitor( agent_monitor_case, agent_monitor_t )


            else:
                actions, states = model.predict(
                        observation = observations,
                        state = states,
                        episode_start = episode_starts,
                        deterministic = True,
                    ) 

        new_observations, rewards, dones, infos = env.step(actions)
        current_rewards += rewards
        current_lengths += 1
        for i in range(n_envs):
            # reset states when done
            if dones[i] and (states is not None): states[i] = None
                
            if episode_counts[i] < episode_count_targets[i]:
                # unpack values so that the callback can access the local variables
                reward = rewards[i]
                done = dones[i]
                info = infos[i]
                episode_starts[i] = done

                if callback is not None:
                    callback(locals(), globals())

                if dones[i]:
                    if is_monitor_wrapped:
                        # Atari wrapper can send a "done" signal when
                        # the agent loses a life, but it does not correspond
                        # to the true end of episode
                        if "episode" in info.keys():
                            # Do not trust "done" with episode endings.
                            # Monitor wrapper includes "episode" key in info if environment
                            # has been wrapped with it. Use those rewards instead.
                            episode_rewards.append(info["episode"]["r"])
                            episode_lengths.append(info["episode"]["l"])
                            # Only increment at the real end of an episode
                            episode_counts[i] += 1
                    else:
                        episode_rewards.append(current_rewards[i])
                        episode_lengths.append(current_lengths[i])
                        episode_counts[i] += 1

                    if return_agent_monitor:                        
                        monitor_collection[f'policy{episode_counts[i]}'] = stack_arrays_monitor( agent_monitor_case )
                        agent_monitor_case = reset_monitor()

                    if not isinstance(model, MLP): model.reset_states(reset=True)

                    if rram_noise:
                        # reset original weights
                        if hasattr( model, 'reset_weights'): model.reset_weights()
                        # apply RRAM weight model
                        if hasattr( model, 'inject_RRAM_noise'): model.inject_RRAM_noise()

                    # if not isinstance( model, MLP_agent ): model.reset_states(reset=True) # TODO: remove!!

                    current_rewards[i] = 0
                    current_lengths[i] = 0

        observations = new_observations

        if render:
            env.render()

    # restore original weights in case of rram testing
    if rram_noise:
        # reset original weights
        if hasattr( model, 'reset_weights'): model.reset_weights()

    # collect info on Reward
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)

    # collect info on Length
    mean_length = np.mean(episode_lengths)
    std_length = np.std(episode_lengths)

    if reward_threshold is not None:
        assert mean_reward > reward_threshold, "Mean reward below threshold: " f"{mean_reward:.2f} < {reward_threshold:.2f}"
    else:
        if return_agent_monitor:
            return [mean_reward, std_reward], [mean_length, std_length], monitor_collection
        else:
            return [mean_reward, std_reward], [mean_length, std_length]
        

def reset_monitor( ):
    return {
        'spikes_encoder' : [],
        'spikes_decoder' : [],
        'states_net'     : {},
        'observation'    : [],
        'actions'        : []
        }

def extract_agent_monitor( agent_monitor_parent, agent_monitor, max_length=1000, pad_length=False ):
    assert list(agent_monitor_parent.keys()) == list(agent_monitor.keys()), "ERROR: mismatch of keys in the agent monitor dictionaries!"
    for key in agent_monitor_parent:
        if key != 'states_net':
            if pad_length:
                agent_monitor[key] = pad_sequence_length( agent_monitor[key], max_length )
            agent_monitor_parent[key].append(agent_monitor[key])
        else: # now treat the states_net
            assert isinstance( agent_monitor[key], dict ), "ERROR: agent_monitor[states_net] is not a dictionary"
            for subkey in agent_monitor[key]:
                if subkey not in agent_monitor_parent[key].keys(): 
                    agent_monitor_parent[key][subkey] = [agent_monitor[key][subkey]]
                else: 
                    agent_monitor_parent[key][subkey].append(agent_monitor[key][subkey])
    return agent_monitor_parent

def stack_arrays_monitor( agent_monitor ):
    for key, value in agent_monitor.items(): 
            if key != 'states_net':
                agent_monitor[key] = np.stack( value )
            else:
                for subkey in agent_monitor[key]:
                    agent_monitor[key][subkey] = np.stack( agent_monitor[key][subkey] )
    return agent_monitor

def pad_sequence_length( arr, target_t = 1000):
    # convert to array
    arr = np.array(arr)
    # Example array of shape (t, b, s)
    assert len(arr.shape) > 1, "ERROR, array to be padded only has one dimension!"

    # Compute current t
    current_t = arr.shape[0]

    # Only pad if necessary
    if current_t < target_t:
        pad_width = ((0, target_t - current_t), (0, 0), (0, 0))  # pad only along first axis
        padded_arr = np.pad(arr, pad_width, mode='constant', constant_values=0)
    else:
        padded_arr = arr[:target_t]  # optional: crop if too long

    return list( padded_arr )
