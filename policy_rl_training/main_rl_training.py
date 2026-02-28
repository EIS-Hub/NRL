from typing import Any, ClassVar, Optional, TypeVar, Union

import sys, os, time
import yaml
import torch
import datetime
import numpy as np
import torch.nn as nn
import gymnasium as gym
import torch.multiprocessing as mp

from utils.utils_environment import load_env, sync_vec_normalize, has_input_norm
from utils.utils import set_seed, select_device, merge_dicts

from models.ANN_models import MLP
from policy_rl_training.main_sac import SAC #customized SAC
from stable_baselines3.sac.policies import MlpPolicy as MLPSAC
from stable_baselines3.common.vec_env import VecNormalize, sync_envs_normalization, unwrap_vec_normalize
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import BaseCallback, StopTrainingOnRewardThreshold, CallbackList
from policy_rl_training.utils_sac import EvalCallback
from utils.utils_logger_backend import MultiLogger


# >>> NEW: import your custom SAC policy (from the file we created earlier)
# Adjust the import path if you placed the file elsewhere.
try:
    from models.SAC_policy import MlpPolicy as CustomSACPolicy  # our SACPolicy that accepts mu_logstd_net
except Exception:
    CustomSACPolicy = None  # fall back gracefully if not available

# Passing arguments from argparser
import argparse

# ----------------------------------------------------------------------------
__RL_training_algo__ = {
    'sac' : SAC
}
__RL_policy__ = {
    'sac' : MLPSAC
}


def select_rl_training_algo(hp_dict: dict):
    '''
    A function that selects the policy, from the dictionaries just above
    '''
    if 'rl_algo' not in hp_dict.keys():
        print("WARNING: your hp_dict dictionary does not specify an RL algorithm. Selecting PPO by default")
        rl_algo_key = 'sac'
    else:
        rl_algo_key = hp_dict['rl_algo']
        if rl_algo_key not in __RL_training_algo__.keys():
            print(f"WARNING: your RL algo key {rl_algo_key} in hp_dict is not in {__RL_training_algo__.keys()}. Using SAC by default")
            rl_algo_key = 'sac'

    # select RL algo
    rl_algo = __RL_training_algo__[rl_algo_key]
    # select hyperparams
    hp_key = rl_algo_key + '_params'
    if hp_key not in hp_dict.keys():
        print(f'WARNING: HP params not specified for {rl_algo_key}. Using default HPs for the RL training algo.')
        hps = {}
    else: hps = hp_dict[ hp_key ]

    # select policy
    policy = __RL_policy__[rl_algo_key]

    # policy's HPs
    hp_policy = {}
    hp_policy_key = rl_algo_key + '_network_params'
    if hp_policy_key not in hp_dict.keys():
        print(f"WARNING: HPs for policy not found in hp_dict, using default values")
    else:
        if not 'policy_kwargs' in hp_dict[hp_policy_key]:
            print('WARNING: policy_kwargs not provided as string or dict, using an empty dict instead')
        else:
            if isinstance( hp_dict[hp_policy_key]['policy_kwargs'], str):
                hp_policy = eval( hp_dict[hp_policy_key]['policy_kwargs'] )
            elif not isinstance( hp_dict[hp_policy_key]['policy_kwargs'], dict ):
                print('WARNING: policy_kwargs not provided as string or dict, using an empty dict instead')

    return rl_algo, hps, policy, hp_policy


# 2) Callback that syncs stats at a chosen cadence (e.g., every eval)
class SyncVecNormalizeCallback(BaseCallback):
    def __init__(self, train_env, eval_env, sync_every: int = 1, verbose: int = 0):
        super().__init__(verbose)
        self.train_env = train_env
        self.eval_env = eval_env
        self.sync_every = sync_every
        self._counter = 0

    def _on_step(self) -> bool:
        self._counter += 1
        if self._counter % self.sync_every == 0:
            # Copies obs_rms and ret_rms if both are VecNormalize
            sync_envs_normalization(self.train_env, self.eval_env)
        return True


class PolicyRLTraining:
    def __init__(self, 
                 config: dict, 
                 env_id: str,
                 env: gym.Env, 
                 env_eval : gym.Env = None,
                 model : Optional[SAC] = None,
                 logger : Optional[MultiLogger] = None,
                 device:str ='cpu',
                 # >>> NEW:
                 mu_logstd_net: nn.Module | None = None,
                 mu_logstd_net_student: nn.Module | None = None,
                 finetune_flag : bool = False,
                 verbose : bool = False
                ):
        # assert isinstance(env.action_space, gym.spaces.Box)
        self.cfg = config
        self.env_id = env_id
        self.device = device
        self._mu_logstd_net = mu_logstd_net
        self._mu_logstd_net_student = mu_logstd_net_student

        # ======================
        # 1. Setup Environment
        # ======================
        self.env = env
        if env_eval is None: self.env_eval = env
        else: self.env_eval = env_eval
        self.env_id = self.cfg.get('env_id', 'HalfCheetah-v5') # TODO: get env id from env itself


        # ======================
        # 2. Prepare Model
        # ======================
        # select the policy and algorithm types
        trainer, hp_trainer, policy, hp_policy = select_rl_training_algo(self.cfg)

        # Make a local copy we can mutate safely
        hp_policy = dict(hp_policy) if hp_policy is not None else {}

        # >>> If user provided mu_logstd_net and algo is SAC, swap in the custom policy and inject the module
        if (self._mu_logstd_net is not None) and (self.cfg.get('rl_algo', 'sac').lower() == 'sac'): #TODO: extend this to PPO and TD3
            if CustomSACPolicy is None:
                raise ImportError("custom_sac_policies.MlpPolicy not found. Please ensure the file is on PYTHONPATH.")
            policy = CustomSACPolicy
            hp_policy['mu_logstd_net'] = self._mu_logstd_net
            print('>> Teacher using a custom actor')
        # >>> If user provided mu_logstd_net and algo is PPO, swap in the custom policy and inject the module
        if (self._mu_logstd_net is not None) and (self.cfg.get('rl_algo', 'sac').lower() == 'ppo'):
            if CustomPPOPolicy is None:
                raise ImportError("custom_sac_policies.MlpPolicy not found. Please ensure the file is on PYTHONPATH.")
            policy = CustomPPOPolicy
            hp_policy['mu_logstd_net'] = self._mu_logstd_net
            print('>> Teacher using a custom actor')

        # If a ready-made model is passed, just use it (don’t over-constrain the type)
        if model is not None:
            self.model = model
        else:

            # an attribute for the logger
            if finetune_flag: 
                self.training_phase = 'finetune'
                # forcing to skip dataset-collection
                self.cfg['skip_dataset_collection'] = True
            else: self.training_phase = 'train'

            self.model = trainer(
                **hp_trainer,
                policy=policy,
                policy_kwargs=hp_policy,
                env=self.env,
                verbose=1,
                seed=self.cfg.get('seed', 0),
                custom_logger = logger,
                training_phase = self.training_phase,
                device=self.device,
            )

        # set a logger #TODO: define all these paths from the outside maybe??
        rl_algo = self.cfg.get( 'rl_algo', 'sac' ).lower()
        seed    = self.cfg.get( 'seed', 0 )
        if finetune_flag: self.path_log = f"logs/{self.env_id}/student/{rl_algo}_finetune_seed{seed}"
        else: self.path_log = f"logs_teacher/{self.env_id}/teacher/{rl_algo}_seed{self.cfg['seed']}"
        logger_sb3 = configure( self.path_log, [ "csv", "log"])
        self.model.set_logger(logger_sb3)
        # set callbacks for logging
        self.eval_callback = EvalCallback(self.env_eval, best_model_save_path=self.path_log,
                                    log_path=self.path_log, eval_freq=self.cfg.get( 'eval_freq', 10_000),
                                    deterministic=True, render=False)
        
        self.sync_cb = SyncVecNormalizeCallback(self.env, self.env_eval, sync_every=1)  # sync before every eval
        self.callback = CallbackList([self.sync_cb, self.eval_callback])
        self.best_reward = - float('inf')

    
    
    def _make_eval_stop_callback(self, reward_threshold: float, tag: str):
        """
        Build an EvalCallback that stops when mean reward >= reward_threshold.
        `tag` is used only for saving paths per-threshold.
        """
        if reward_threshold is None:
            eval_cb = EvalCallback(
                self.env_eval,  # you can pass a separate eval_env if you prefer
                eval_freq=self.cfg.get( 'eval_freq', 10_000 ),
                best_model_save_path=self.path_log,
                log_path=self.path_log,
                deterministic=True,
                render=False,
                verbose=1,
            )
            return eval_cb
        else:
            stop_cb = StopTrainingOnRewardThreshold(reward_threshold=reward_threshold, verbose=1)
            eval_cb = EvalCallback(
                self.env_eval,  # you can pass a separate eval_env if you prefer
                callback_on_new_best=stop_cb,
                eval_freq=self.cfg.get( 'eval_freq', 10_000 ),
                best_model_save_path=self.path_log,
                log_path=self.path_log,
                deterministic=True,
                render=False,
                verbose=1,
            )
            return eval_cb
        
        
    def update_env(self, env, env_eval):
        '''Update of the model env and callbacks's envs'''
        # model environment update
        self.env, self.env_eval = env, env_eval
        self.model.env = env
        # set callbacks for logging
        self.eval_callback = EvalCallback(env_eval, best_model_save_path=self.path_log,
                                    log_path=self.path_log, eval_freq=self.cfg.get( 'eval_freq', 10_000),
                                    deterministic=True, render=False)
        
        self.sync_cb = SyncVecNormalizeCallback(env, env_eval, sync_every=1)  # sync before every eval
        self.callback = CallbackList([self.sync_cb, self.eval_callback])


    # ======================
    # 3. Train the model
    # ======================
    def learn_single_run(self, env=None, env_eval=None):
        if self.cfg['train_model']:
            # update the environment
            if env is not None and env_eval is not None:
                self.update_env(env, env_eval)
            # start timer
            start = time.time()
            self.model.learn(total_timesteps=int(self.cfg['time_step_train']), 
                             progress_bar=True, 
                             callback=self.callback)

            # save the model after learning
            if self.cfg.get( 'save_model', True ):
                path_save = self.path_log + f'/model.pth'
                torch.save( self.model.policy.state_dict(), path_save )
                print(f'-- Model state dict saved in {path_save}')
                # check input normalization
                if has_input_norm(self.env):
                        VecNormalize.save( self.env, self.path_log + "/vec_normalize.pkl" )

            end_train = time.time()  # finish timer
            print(f'-- Training duration {end_train-start:.2f} s')
        else: print('++ Teacher training is skipped ++')


    def learn(self, env:gym.Env=None, 
                    env_eval:gym.Env=None,
                    time_step_train=None):
        """
        Train the teacher. If `reward_thresholds` are provided (and non-empty),
        iterate through them in ascending order. After each threshold is reached:
        - optionally save the model
        - optionally collect a dataset
        If no thresholds are provided, train until `time_step_train`.
        """
        if not self.cfg['train_model']:
            print('++ Teacher training is skipped ++')
            return
        
        # update envs
        if env is not None and env_eval is not None:
            self.update_env(env, env_eval)

        if time_step_train is None:
            total_budget = int(self.cfg['time_step_train'])
        else: 
            total_budget = time_step_train
        start_time = time.time()

        thresholds = self.cfg.get('reward_thresholds', None)
        if thresholds is None or len(thresholds) == 0:
            # vanilla: single run to budget
            self.model.learn(
                total_timesteps=total_budget,
                progress_bar=True,
                callback=self.callback,  # periodic eval
            )
            # post-run actions (save, maybe vecnorm)
            if self.cfg.get('save_model', True):
                path_save = os.path.join(self.path_log, 'model.pth')
                torch.save(self.model.policy.state_dict(), path_save)
                print(f'-- Model state dict saved in {path_save}')
                if has_input_norm(self.env):
                    VecNormalize.save(self.env, os.path.join(self.path_log, "vec_normalize.pkl"))
            print(f'-- Training duration {time.time()-start_time:.2f} s')
            
            # collect dataset
            if not self.cfg.get('skip_dataset_collection', False):
                self.collect_dataset()
            return env, env_eval

        # multi-threshold mode
        thresholds = sorted(thresholds)
        # default post-actions
        save_on_thr = self.cfg.get('save_on_threshold', self.cfg.get('save_model', True))
        collect_on_thr = self.cfg.get('collect_on_threshold', not self.cfg.get('skip_dataset_collection', False))

        # We will chain multiple .learn() calls, so do not reset the SB3 step counter
        for i, thr in enumerate(thresholds, start=1):
            tag = f"{i}_{int(thr)}"
            remaining = total_budget - int(self.model.num_timesteps)
            if remaining <= 0:
                print(f"-- Budget exhausted before reaching threshold {thr}.")
                break

            print(f"\n=== Threshold {i}/{len(thresholds)}: target mean reward >= {thr} ===")
            eval_stop_cb = self._make_eval_stop_callback(reward_threshold=thr, tag=tag)
            self.callback = CallbackList([self.sync_cb, eval_stop_cb])
            # train until either we hit the threshold (callback stops) or budget ends
            self.model.learn(
                total_timesteps=remaining,
                reset_num_timesteps=False,
                progress_bar=True,
                callback=self.callback,
            )

            # Did we actually hit the threshold (vs. just finished the budget)?
            hit = (self.model.num_timesteps < total_budget)  # if stopped early, we hit the threshold
            # More robust: you could track best_mean_reward via the logger; here we rely on early stop.

            if hit:
                print(f"-- Reached threshold {thr} at {self.model.num_timesteps} steps.")

                if save_on_thr:
                    # save a snapshot for this threshold
                    path_thr = os.path.join(self.path_log, f'model_R{thr}.pth')
                    torch.save(self.model.policy.state_dict(), path_thr)
                    print(f'-- Saved threshold snapshot: {path_thr}')
                    if has_input_norm(self.env):
                        VecNormalize.save(self.env, os.path.join(self.path_log, f"vec_normalize_R{thr}.pkl"))

                if collect_on_thr:
                    # collect a dataset snapshot tagged with the threshold
                    was_skip = self.cfg.get('skip_dataset_collection', False)
                    self.cfg['skip_dataset_collection'] = False
                    # temporarily change save path name inside collect_dataset by shadowing save destination
                    # simplest approach: reuse collect_dataset and rename the file afterward
                    self.collect_dataset(reward_threshold=thr)
                    # rename dataset to include the tag
                    # src = os.path.join(self.path_log, 'dataset.npz')
                    # dst = os.path.join(self.path_log, f'dataset_thr_{tag}.npz')
                    # if os.path.exists(src):
                    #     os.replace(src, dst)
                        # print(f'-- Saved dataset snapshot: {dst}')
                    self.cfg['skip_dataset_collection'] = was_skip
            else:
                print(f"-- Did not reach threshold {thr} before budget. Stopping.")
                break


        ### conclude the learning with remaining steps
        remaining = total_budget - int(self.model.num_timesteps)
        if remaining <= 0:
            print(f"-- Budget exhausted before reaching threshold {thr}.")
            # break
        eval_cb = self._make_eval_stop_callback(reward_threshold=None, tag=tag)
        self.callback = CallbackList([self.sync_cb, eval_cb])
        # train until or budget ends
        self.model.learn(
            total_timesteps=remaining,
            reset_num_timesteps=False,
            progress_bar=True,
            callback=self.callback,
        )
        # post-run actions (save, maybe vecnorm)
        if self.cfg.get('save_model', True):
            path_save = os.path.join(self.path_log, 'model_final.pth')
            torch.save(self.model.policy.state_dict(), path_save)
            print(f'-- Model state dict saved in {path_save}')
            if has_input_norm(self.env):
                VecNormalize.save(self.env, os.path.join(self.path_log, "vec_normalize_final.pkl"))

        if not self.cfg.get('skip_dataset_collection', False):
            self.collect_dataset()

        print(f'-- Training duration {time.time()-start_time:.2f} s')

        return env, env_eval



    # ======================
    # 4. Load Checkpoint. TODO: load the best checkpoint!!! Not the last one!
    # ======================
    def load_model(self):
        if self.cfg.get('load_model', False):
            # load the policy model
            target_device = torch.device('cpu') if str(self.device) == 'cpu' else self.device
            state_dict = torch.load(
                self.path_log + f'/model.pth',
                map_location=target_device,
                weights_only=False
            )
            self.model.policy.load_state_dict( state_dict )
            # load the environment stats as well
            if os.path.exists( self.path_log + f"/vec_normalize.pkl" ):
                self.env = VecNormalize.load( self.path_log + f"/vec_normalize.pkl" , self.env )
                self._vec_normalize_env = unwrap_vec_normalize(self.env)
    

    def evaluate_model(self):
        # evaulate the policy
        eval_env = self.env
        toggled_training = False
        if hasattr(eval_env, 'training'):
            eval_env.training = False  # set the stats update to false
            toggled_training = True
        rewards_evaluated = evaluate_policy( self.model.policy, env=eval_env )
        if toggled_training:
            eval_env.training = True  # back to training mode
        print(f'Final evaluation after training:')
        print(f'Average reward: {rewards_evaluated[0]:.0f} +- {rewards_evaluated[1]:.0f}')


    # ======================
    # 5. Collect dataset
    # ======================
    def collect_dataset(self, reward_threshold:float = None):
        if not self.cfg.get( 'skip_dataset_collection', False ):

            # loading the teacher model
            self.load_model()
            print('-- Teacher model loaded!')

            # evaluate the model (just to make sure numbers - rewards - check out)
            print('-- Evaluate loaded teacher')
            self.evaluate_model()

            ### Storage for collected data
            rollout_data = {"obs": [], "actions": [], "rewards": [], "next_obs": [], "dones": [], 
                            "mean_actions": [], "log_std": [],
                            }

            def _unwrap_reset(reset_output):
                """Support both gym and gymnasium reset signatures."""
                if isinstance(reset_output, tuple) and len(reset_output) == 2:
                    return reset_output[0]  # (obs, info)
                return reset_output

            def _unwrap_step(step_output):
                """Support both gym (4-tuple) and gymnasium (5-tuple) step signatures."""
                if isinstance(step_output, tuple) and len(step_output) == 5:
                    next_obs, reward, terminated, truncated, info = step_output
                    done = np.logical_or(terminated, truncated)
                else:
                    next_obs, reward, done, info = step_output
                return next_obs, reward, done, info

            def collect_rollout_data(env, model, num_episodes=10):
                for episode in range(num_episodes):
                    obs = _unwrap_reset(env.reset())
                    done = False

                    # reset actor/policy
                    if isinstance( self.model, SAC ):
                        if hasattr( self.model.policy.actor, 'reset_states' ) and not isinstance( self.model.policy.actor, MLP):
                            self.model.policy.actor.reset_states(reset=True)
                    elif isinstance( self.model, PPO ):
                        if hasattr( self.model.policy.action_net, 'reset_states' ) and not isinstance( self.model.policy.action_net, MLP):
                            self.model.policy.action_net.reset_states(reset=True)
                    
                    while not done:

                        # collecting hte hidden 
                        with torch.no_grad():
                            obs_torch = torch.from_numpy(obs).to(device=self.device)

                            # for SAC policies
                            if isinstance( self.model, SAC ):
                                mean_actions, log_std, kwargs = self.model.actor.get_action_dist_params(obs_torch)
                                action = self.model.actor.action_dist.actions_from_params(mean_actions, log_std, deterministic=True, **kwargs).detach().cpu().numpy()
                            elif isinstance( self.model, PPO ):
                                if hasattr(self.model.policy, '_forward_collect_dataset'):
                                    mean_actions, action, _, log_prob = self.model.policy._forward_collect_dataset(obs_torch)
                                    action = action.detach().cpu().numpy()
                                else: 
                                    mean_actions, log_std, kwargs = self.model.policy(obs_torch)
                                    action = mean_actions.detach().cpu().numpy()
                                if hasattr(self.model, 'log_std'): log_std = self.model.log_std
                                else: log_std = log_prob # NOTE: this is not correct... only fallback option
                            else:
                                raise('ERROR: no option for dataset collection other than for SAC and PPO')
                            
                        next_obs, reward, done, _ = _unwrap_step(env.step(action))

                        # Store transition data
                        rollout_data["obs"].append(obs.squeeze(0))
                        rollout_data["actions"].append(action.squeeze(0))
                        rollout_data["mean_actions"].append(mean_actions.detach().cpu().squeeze(0))
                        rollout_data["log_std"].append(log_std.detach().cpu().squeeze(0))
                        rollout_data["rewards"].append(reward.squeeze(0))
                        rollout_data["next_obs"].append(next_obs.squeeze(0))
                        rollout_data["dones"].append(done.squeeze(0))

                        obs = next_obs  # Move to next state

                return rollout_data

            # Collect data from the trained model
            rollout_data = collect_rollout_data(self.env, self.model, num_episodes=self.cfg.get('dataset_episodes', 25) )

            # Convert to NumPy arrays for easier processing
            for key in rollout_data:
                rollout_data[key] = np.array(rollout_data[key])

            # Save the data for later distillation
            if reward_threshold is None:
                path_dataset = self.path_log + f'/dataset.npz'
            else: 
                path_dataset = self.path_log + f'/dataset_R{int(reward_threshold)}.npz'
            np.savez(path_dataset, **rollout_data)
            print("-- Rollout data collection complete! Saved as 'dataset.npz'.")
            return None
        
        else: 
            print("-- Dataset NOT collected from teacher!")
            return None


    def load_teacher_model(self, 
                           path_teacher:    str='logs_teacher', 
                           rl_algo_teacher  :str = 'sac',
                           seed_teacher     :int = 0,
                           reward_threshold_teacher :int = 0, 
                           env              = None,
                           env_eval         = None,
                           load_actor       :bool = False,
                           ):

        # # check that the actor has a custom mu_logstd_net
        # if not hasattr( self.model.policy.actor, 'mu_logstd_net' ):
        #     raise "WARNING: the training algo does NOT feature a custom actor network. Student network is not loaded!"
        # else:
        #     # load the student model into the actor
        #     self.model.policy.actor.mu_logstd_net = student_model

        ### Load the model into Finetuning!
        path_teacher_load = f'{path_teacher}/{self.env_id}/teacher/{rl_algo_teacher}_seed{int(seed_teacher)}'
        if reward_threshold_teacher is not None:
            model_path = f'/model_R{int(reward_threshold_teacher)}.pth'
        else:
            model_path = f'/model.pth'
        if os.path.exists( path_teacher_load + model_path ):
            target_device = torch.device('cpu') if str(self.device) == 'cpu' else self.device
            state_dict = torch.load(
                path_teacher_load + model_path,
                map_location=target_device,
                weights_only=False
            )
            if load_actor:
                self.model.policy.load_state_dict( state_dict )

            else:
                ## load critics from Teacher, not the ACTOR!! The actor is the student
                state_dict_critic, state_dict_critic_target = {}, {}
                for k,v in state_dict.items():
                    if "critic." in k:
                        state_dict_critic[k[7:]] = v
                    if "critic_target." in k:
                        state_dict_critic_target[k[14:]] = v
                self.model.policy.critic.load_state_dict( state_dict_critic )
                self.model.policy.critic_target.load_state_dict( state_dict_critic_target )

            ### load environment as well
            if reward_threshold_teacher is not None:
                teacher_path_vecenv = path_teacher_load + f"/vec_normalize_R{int(reward_threshold_teacher)}.pkl"
            else:
                teacher_path_vecenv = path_teacher_load + f"/vec_normalize.pkl"
            if os.path.exists( teacher_path_vecenv ):
                self.env = VecNormalize.load( teacher_path_vecenv , self.env )
                self.env.training = True
                self.env_eval = VecNormalize.load( teacher_path_vecenv , self.env_eval )
                self.env_eval.training = False
                self._vec_normalize_env = unwrap_vec_normalize(self.env)
                if env is not None:
                    sync_vec_normalize(env, self.env)
                if env_eval is not None:
                    sync_vec_normalize(env_eval, self.env)

        else: print('WARNING: the requested teacher model does not exist')




    def train_teacher(self):
        '''
        The highest-level function that trains the teacher model.
        In order, it performs:
            1. learn policy
            2. save checkpoints
            3. load and evaluate best checkpoint
            4. collect dataset
        '''
        self.learn()
        # self.collect_dataset()


    def save_model_and_env( self, model_name: str = 'model', extention:str='pth', verbose=True ):
        '''
        A simple function that saves the model
        '''
        path_save = self.path_log + f'/{model_name}.{extention}'
        torch.save( self.model.policy.state_dict(), path_save )
        if verbose: print(f'-- Model state dict saved in {path_save}')
        if isinstance(self.env, VecNormalize):
            ### save the environment normalization stats
            VecNormalize.save( self.env, self.path_log + "/vec_normalize.pkl" )


    def finetune_student(self, time_step_train=None,
                        path_teacher     :str = 'logs_teacher', 
                        rl_algo_teacher  :str = 'sac',
                        seed_teacher     :int = 0,
                        reward_threshold_teacher :int = 0, 
                        env:gym.Env=None, 
                        env_eval:gym.Env=None,
                        ):

        # reset the model time-steps
        self.model.num_timesteps = 0

        # transfer the student network to the algorithm
        self.load_teacher_model( 
            path_teacher        = path_teacher, 
            rl_algo_teacher     = rl_algo_teacher,
            seed_teacher        = seed_teacher,
            reward_threshold_teacher = reward_threshold_teacher, 
            env                 = env,
            env_eval            = env_eval,
            )

        # callback for the student finetuning
        self.eval_callback_student = EvalCallback(env_eval, best_model_save_path=self.path_log,
                                    log_path=self.path_log, eval_freq=self.cfg.get( 'eval_freq', 10_000),
                                    deterministic=True, render=False)
        # learning
        self.model.learn( time_step_train, progress_bar=True, 
                             callback=self.eval_callback_student )
        
        self.best_reward = self.eval_callback_student.best_mean_reward
        
        return env, env_eval



def load_teacher_HPs(args):
    # import hyperparams
    file_name = f'configs/teacher/{args.env_id}.yaml'
    with open( file_name ) as f:
        return yaml.safe_load( f )


def get_args_teacher(keep_open:bool = False, parse_known_only = False):
    parser = argparse.ArgumentParser()
    # training args
    parser.add_argument("--save_model", type=bool, default=False)
    parser.add_argument("--train_model", type=bool, default=False)
    parser.add_argument("--load_model", type=bool, default=False)
    parser.add_argument("--skip_dataset_collection", type=bool, default=False)
    parser.add_argument("--dataset_episodes", type=int, default=25)
    parser.add_argument("--time_step_train", type=float, default=2e6) # 5e3
    parser.add_argument("--eval_freq", type=int, default=50_000)
    parser.add_argument("--env_id", type=str, default='HalfCheetah-v5')
    parser.add_argument("--gpu_id", type=str, default='cpu')
    if keep_open:
        return parser
    else:
        if parse_known_only: return parser.parse_known_args()[0]
        else: return parser.parse_args()

if __name__ == '__main__':

    mp.set_start_method('spawn', force=True)

    ### 1. load args and config
    args = get_args_teacher()
    cfg = load_teacher_HPs(args)
    # 1.a merge args and cfg
    cfg = merge_dicts( cfg, args.__dict__ )
    # 1.b load env and teacher path
    env = load_env( env_id=args.env_id, training=True, **cfg['env_params'], seed=int(cfg['seed']) )
    eval_seed = int(cfg['seed']) + 12345 # adding an offset to the seed 
    env_eval = load_env( env_id=args.env_id, training=False, **cfg['env_params'], seed=eval_seed )

    ### 2 select the device
    device = select_device(args, cfg)
    set_seed(cfg['seed'])

    ### 3 define the policy training class
    # Example usage:
    #  - If you want to use the default SB3 policy: pass mu_logstd_net=None (default)
    #  - If you want to plug your custom head: build it and pass as below
    # NOTE: You must ensure `SAC_policy.py` is importable and selected automatically for SAC.
    use_custome_actor = True # <--- switch to use the custom actor in the policy training

    if use_custome_actor :
        mu_logstd_net = MLP(
            in_size=17,
            net_arch={'pi':[256,256]},
            # quant_arch={'pi': [
            #     {'levels' : 16},
            #     {'levels' : 16},
            #     {'levels' : 16}
            # ] },
            out_size=6,
            bias=True,
            activation_fn='relu',
            device=device,
        )
    else: mu_logstd_net = None

    TT = PolicyRLTraining(config=cfg, env=env, env_eval=env_eval, device=device, mu_logstd_net=mu_logstd_net)
    TT.train_teacher( )
    # print(TT.model.actor.optimizer)

    # run with: python -m policy_distillation.main_teacher --time_step_train 25e4 --train_model True --save_model True --eval_freq 20_000
