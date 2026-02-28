
import os
import torch
import warnings
import numpy as np
from typing import Optional, Union

import gymnasium as gym
from gymnasium.wrappers import NormalizeObservation
from utils.utils_environment import load_env, sync_vec_normalize

from stable_baselines3.common import type_aliases
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor, VecNormalize, is_vecenv_wrapped, VecVideoRecorder

########################################
### ===     Capture a Video      === ###
########################################

def make_video(
    model: "type_aliases.PolicyPredictor",
    env: Union[gym.Env, VecEnv],
    n_eval_episodes: int = 1,
    video_length : int = 400,
    deterministic: bool = True,
    warn: bool = True,
    video_fps : int = 30,
    video_folder = None,
    record_states = False,
    ) :

    is_monitor_wrapped = False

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
    frames = []
    recorded_states = []
    episode_rewards = []
    episode_lengths = []

    episode_counts = np.zeros(n_envs, dtype="int")
    # Divides episodes among different sub environments in the vector as evenly as possible
    episode_count_targets = np.array([(n_eval_episodes + i) // n_envs for i in range(n_envs)], dtype="int")

    current_rewards = np.zeros(n_envs)
    current_lengths = np.zeros(n_envs, dtype="int")
    observations = env.reset()
    states = None
    episode_starts = np.ones((env.num_envs,), dtype=bool)
    while (episode_counts < episode_count_targets).any():

        with torch.no_grad():

            if record_states:
                actions, states, recorded_states_t = model.predict(
                        observation = observations,
                        state = states,
                        episode_start = episode_starts,
                        deterministic = True,
                        record_states = record_states
                    ) 
                recorded_states.append( recorded_states_t )
            else:
                actions, states = model.predict(
                        observation = observations,
                        state = states,
                        episode_start = episode_starts,
                        deterministic = True,
                        record_states = False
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
                    current_rewards[i] = 0
                    current_lengths[i] = 0

        observations = new_observations

        if current_lengths[0] < video_length:
            frame = env.render()
            frames.append( frame )

    # actually make the video and save it
    if video_folder is None:
        video_folder = "../videos/random_video.mp4"

    # try storing the video
    try: 
        import imageio
        os.makedirs(video_folder, exist_ok=True)
        video_file_name = os.path.join(video_folder, 'video.mp4')
        print( '-- Saving the video of the rollout at the location: {}'.format( video_file_name) )
        imageio.mimsave(video_file_name, frames, fps=video_fps)
    except:
        print('-- Video Saving NOT SUPPORTED on this device. imageio not loaded correctly')

    # collect info on Reward
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)

    # collect info on Length
    mean_length = np.mean(episode_lengths)
    std_length = np.std(episode_lengths)

    return mean_reward, std_reward, recorded_states

def record_video(self, 
                 config,
                 video_folder:Optional[str]=None, 
                 verbose:Optional[bool]=True, 
                 student:Optional[bool]=True
):
    
    if student:
        model = self.model
        folder_name = f"student/{config['student_type']}_seed{config['seed']}"
    else: 
        model = self.model_teacher
        folder_name = f"teacher/mlp_seed{config['seed']}"
    
    # create an environment with render='rgb' --> synch with self.env
    if verbose: print('-- Video Recording Start')
    env_video = load_env(
        env_id=config['env_id'],
        training=False,
        seed = config['seed'],
        render_mode='rgb_array',
        **{'input_normalization':True},
    )
    sync_vec_normalize(env_video, self.env)
    # run the video
    if video_folder is None:
        video_folder = f"videos/{config['env_id']}/{folder_name}"
    # video_folder = self.checkpoint_path + '/video_student'
    vid_mean, vid_std, _ = make_video(
        model, env_video, 1, config.get('video_length', 400), True, True, 30, video_folder, False
    )
    if verbose: print(f"(Video) Reward={vid_mean:.1f}±{vid_std:.1f}")