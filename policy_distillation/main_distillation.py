# attach parent directory
import sys, os, time, copy

import math
import torch
import gymnasium as gym
import torch.optim as optim
import torch.multiprocessing as mp
from functools import partial

from utils.utils import set_seed, select_device
from policy_distillation.utils_teacher_dataset import load_teacher_dataset
from utils.utils_environment import load_env, get_env_info

# custom rollout eval function
from utils.utils_evaluate import evaluate_policy_masked

from policy_distillation.utils_train_student import (
    load_env_from_teacher, load_student_HPs, 
    retrieve_value, composite_student_loss,
    config_lr_scheduler, sync_vec_normalize, 
    update_lr_scheduler
)
from policy_distillation.utils_student_plots import (
    plot_actions_rollouts, plot_actions_vs_targets,
    collect_monitors, plot_hidden_activations_rollout
)
from models.SNN_models import SNN
from models.ANN_models import RNN, MLP

# import logger
from utils.utils_logger import build_logger, prune_invalid
from utils.utils_logger_backend import MultiLogger, BaseLogger


mp.set_start_method('spawn', force=True)
import argparse

# ----------------------------------------------------------------------------
__dict_model__ = {
    'snn': SNN, 
    'rnn': RNN, 
    'mlp': MLP
}

def merge_dicts(x, y):
    z = x.copy()   # start with keys and values of x
    z.update(y)    # modifies z with keys and values of y
    return z

class PolicyDistillation:
    def __init__(self, 
                 env: gym.Env, 
                 config: dict, 
                 model = None, # TODO: specify type
                 logger = None,
                 dataloader = None,
                 device:str ='cpu',
                 model_best = None, # TODO: specify type
                ):
        # assert isinstance(env.action_space, gym.spaces.Box)
        self.cfg = config
        self.device = device
        self.epoch_counter = 0

        # ======================
        # 1. Setup Environment and dataloader
        # ======================
        self.env = env
        self.env_eval = env
        self.recurrent_agent = ( self.cfg['student_type'] in ['snn', 'mosaic', 'rsnn', 'rnn'] )
        if isinstance( self.env.action_space, gym.spaces.Discrete ):
            action_mode = 'discrete'
            in_size, out_size = self.env.observation_space.shape[0], self.env.action_space.n

        else:
            action_mode = 'continuous'
            in_size, out_size = self.env.observation_space.shape[0], self.env.action_space.shape[0]
        self.in_size, self.out_size = in_size, out_size
        
        # ======================
        # 2. Dataset and Paths
        # ======================
        # NOTE! This will edit the env stats! which might be used for the finetuning phase
        if dataloader is None:
            self.load_teacher_env_and_data( cfg_teacher = None )


        # ======================
        # 3. Prepare Model
        # ======================
        if model is None:
            ### define the student model from config
            model_class = __dict_model__[ self.cfg['student_type'] ]
            self.model = model_class(
                in_size=in_size, out_size=out_size, device=device,
                action_mode =action_mode,
                **self.cfg['network_params']['policy_kwargs']
            )
        else: self.model = model # TODO: make checks on the model
        if model_best is None: self.model_best = copy.deepcopy(self.model)
        else: self.model_best = model_best
        self.best_reward = - float('inf')

        # Optimizer and Loss function
        lr_base = self.cfg.get( 'lr', 1e-3 )
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr_base)
        self.scheduler = config_lr_scheduler( self.optimizer, self.cfg['epochs'], self.cfg, verbose=True )
        lambda_kl = self.cfg.get( 'lambda_kl', 0 )
        lambda_smooth = self.cfg.get( 'lambda_smooth', 0 )
        lambda_diff   = self.cfg.get( 'lambda_diff', 0 )
        self.loss_fn = partial( composite_student_loss, lambda_kl=lambda_kl, lambda_diff=lambda_diff, lambda_smooth=lambda_smooth )


        # ======================
        # 4. Logger
        # ======================
        if logger is None or not isinstance(logger, (MultiLogger, BaseLogger)):
            logger = build_logger(
                self.cfg,
                phase="distill",
                enable_wandb=self.cfg.get('logger', {}).get("wandb", False),        # or drive with an argparse flag
                project=self.cfg.get('logger', {}).get("wandb_project", "mosaic_rl"),
                group=f'distill-{self.cfg["env_id"]}',
                job_type="distill",
                mode=self.cfg.get('logger', {}).get("wandb_mode", None),           # "online" | "offline" | "disabled"
                tags=[self.cfg["env_id"], "distill", self.cfg.get("student_type", "mlp")]
                )
        self.logger = logger
        self.logger.log_config(self.cfg)
        self.path_checkpoints = self.logger.backends[0].dir_path

        # ======================
        # 5. Load Checkpoint
        # ======================
        self.checkpoint_path = os.path.join(self.path_checkpoints, 'best_model.pt')
        if self.cfg.get('load_logs') and os.path.exists(self.checkpoint_path):
            print('Loading checkpoint...')
            checkpoint = torch.load(self.checkpoint_path, map_location=device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


    def save_checkpoint(self, epoch, epoch_loss, best_reward):
        '''
        Save a chekpoint for the model
        '''
        torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    # 'loss': loss.item(),
                    'loss': float(epoch_loss),
                    'reward': best_reward,
                    }, self.checkpoint_path)
        if self.cfg.get('verbose', False):
            print("++ Best model saved!")


    def evaluate_student(self):
        [reward_mean, reward_std], [mean_l, std_l] = evaluate_policy_masked(self.model, env=self.env, 
                                                            rram_noise=self.cfg.get('rram_noise', False),
                                                            return_agent_monitor=False)
        print(f"Student Eval: Reward={reward_mean:.1f}±{reward_std:.1f}, Length={mean_l:.2f} +/- {std_l:.2f}")
        return [reward_mean, reward_std], [mean_l, std_l]

    
    def loss_spike_freq_adaptation( self, lambda_freq : float = 0, mean_freq: float = 0, n_distill_steps: int = 1 ):
        assert isinstance( self.model, (SNN, MOSAIC) ), f"ERROR: the agent {self.model} is not a spiking model (SNN or MOSAIC)"
        assert hasattr(self.model, 'spike_count'), f"ERROR: the model does not track the spike_count variable for Spike Freq adaptation"
        n_distill_steps = max(int(n_distill_steps), 1)
        spike_rate = self.model.spike_count / n_distill_steps
        loss_freq = lambda_freq * ( spike_rate - mean_freq )**2
        # reset spike count to zero
        self.model.spike_count = 0.
        return loss_freq, spike_rate


    def load_teacher_env_and_data(self, cfg_teacher:dict = None):

        # check the input config
        cfg_load = copy.deepcopy( self.cfg )
        if 'reward_threshold_teacher' not in cfg_load:
            cfg_load['reward_threshold_teacher'] = None
        if cfg_teacher is not None: cfg_load.update( cfg_teacher )

        # load env with stats
        self.env, path_teacher = load_env_from_teacher(None, 
                                                        hp_dict=cfg_load, 
                                                        env=self.env,
                                                        reward_threshold=cfg_load['reward_threshold_teacher'])
    
        
        # load dataloader
        self.dataloader = load_teacher_dataset( cfg_load['batch_size'], 
                                                cfg_load['sequence_length'], 
                                                path_teacher, 
                                                recurrent_agent=self.recurrent_agent,
                                                reward_threshold=cfg_load['reward_threshold_teacher'])
    

    def update_env(self, env:gym.Env, env_eval:gym.Env=None):
        '''Updating the environments in the Student class'''
        self.env = env
        self.env_eval = env_eval
        

    def learn(self, 
              env: gym.Env = None,
              env_eval : gym.Env = None,
              epochs_train_student : int = None, 
              eval_every : int = None,
              cfg_teacher : dict = None,
              load_model_best : bool = False,
                ):
        
        # load best model - if selected
        if load_model_best:
            self.model = copy.deepcopy(self.model_best) # TODO: check that using copy.deepcopy(model) is efficient. Are there more efficient alternatives?

        # update envs
        if env is not None:
            if env_eval is None:
                env_eval = env
            self.update_env(env, env_eval)
        elif self.env_eval is None:
            self.env_eval = self.env

        if epochs_train_student is None:
            epochs_train = self.cfg.get('epochs_train_student', 50)
        else: epochs_train = epochs_train_student

        if eval_every is None:
            eval_every = self.cfg.get('eval_every', 5)
        else: eval_every = eval_every

        ### Load dataset and env normalization statistics if 'path_teacher' is speficied
        # check teacher config
        if cfg_teacher is not None and isinstance(cfg_teacher, dict):
            print('Loading a new dataloader and env stats')
            self.load_teacher_env_and_data(cfg_teacher=cfg_teacher)
            sync_vec_normalize(self.env_eval, self.env)


        # set the environment 'training' arg to false
        if hasattr(self.env, "training"):
            self.env.training = False
        
        # ======================
        # 5. Training Loop
        # ======================
        start_time = time.time()
        epochs_loss_hist = []
        start_train_time = time.time()

        for epoch in range(epochs_train):
            self.epoch_counter += 1
            epoch_loss = 0.0
            # loss fn components
            epochs_loss_mse     = 0.0
            epochs_loss_kl      = 0.0
            epochs_loss_smooth  = 0.0
            epochs_loss_diff    = 0.0
            epochs_loss_freq    = 0.0 # only defined for SNNs
            epochs_spike_rate   = 0.0
            n_batches_spike     = 0

            # for the logs
            fig_actions = math.nan
            monitors_dict = {'distill_monitors': math.nan}
            actions_plot = None
            hidden_figs  = None

            for batch in self.dataloader:

                # get the state and target action
                obs = batch["obs"].to(self.device, non_blocking=True)
                dones = batch["done"].to(self.device, non_blocking=True)
                # teach_actions = batch["action"].to(self.device, non_blocking=True) #NOTE: be careful if you learn mean_actions or actions
                teach_mean_actions = batch['mean_action'].to(self.device, non_blocking=True)
                teach_log_std = batch['log_std'].to(self.device, non_blocking=True)

                self.optimizer.zero_grad()
                n_distill_steps = 1
                
                ### Unified sequence processing
                if self.recurrent_agent or self.cfg['student_type'] in ['snn', 'mosaic', 'rnn']:
                    self.model.reset_states(reset=True)
                    predicted_actions = []
                    n_distill_steps = obs.shape[0]
                    for obs_t, done_t in zip(obs, dones):
                        actions, log_std = self.model(obs_t, episode_starts=done_t, deterministic = True)
                        predicted_actions.append(actions)
                    predicted_actions = torch.stack(predicted_actions)

                else:
                    predicted_actions, log_std = self.model(obs, deterministic = True)

                loss, loss_dict = self.loss_fn(predicted_actions, teach_mean_actions, log_std, teach_log_std)

                if hasattr(self.model, 'spike_count'):
                    loss_freq, spike_rate = self.loss_spike_freq_adaptation(
                        self.cfg['lambda_freq'],
                        self.cfg.get('mean_freq', 0),
                        n_distill_steps=n_distill_steps,
                    )
                    loss += loss_freq     
                    epochs_spike_rate += float(spike_rate.item())
                    n_batches_spike += 1
                else:
                    loss_freq = None
                    
                
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

                if loss_dict['loss_mse']    is not None: epochs_loss_mse    += loss_dict['loss_mse']
                if loss_dict['loss_kl']     is not None: epochs_loss_kl     += loss_dict['loss_kl']
                if loss_dict['loss_smooth'] is not None: epochs_loss_smooth += loss_dict['loss_smooth']
                if loss_dict['loss_diff']   is not None: epochs_loss_diff   += loss_dict['loss_diff']
                if loss_freq is not None: epochs_loss_freq += loss_freq.item()

            # update LR scheduler
            update_lr_scheduler(self)

            epochs_loss_hist.append( epoch_loss )
            epoch_train_time = time.time()

            ### Evaluation every few epochs
            if (epoch + 1) % eval_every == 0:
                if not isinstance(self.model, MLP): self.model.reset_states(reset=True)

                if self.cfg.get('monitor_state', False):
                    [reward_mean, reward_std], [mean_l, std_l], monitors_dict, actions_plot, monitor_collection = collect_monitors(self)
                    if self.cfg.get('plot_hidden_states', False):
                        hidden_figs = plot_hidden_activations_rollout(monitor_collection, heatmap=True)
                    else: hidden_figs = None
                else:
                    [reward_mean, reward_std], [mean_l, std_l] = evaluate_policy_masked(self.model, env=self.env_eval,
                                                                    rram_noise=self.cfg.get('rram_noise', False),
                                                                    return_agent_monitor=False)
                    monitors_dict = {'distill_monitors': math.nan}
                    hidden_figs = None


                # [reward_mean, reward_std], [mean_l, std_l] = evaluate_policy_masked(self.model, env=self.env, rram_noise=self.cfg.get('rram_noise', False))
                last_eval_mean_rew, last_eval_std_rew, last_eval_ep_len = reward_mean, reward_std, mean_l
                print(f"Epoch {epoch+1}/{epochs_train}: Loss: {epoch_loss:.4f}, Reward={reward_mean:.1f} ± {reward_std:.1f}, Length={mean_l:.2f} +/- {std_l:.2f}")
                if reward_mean > self.best_reward:
                    self.best_reward = reward_mean
                    self.save_checkpoint(epoch, epoch_loss, self.best_reward)
                    self.model_best = copy.deepcopy(self.model)

                ### MONITOR LOGs

                # --- Actions vs Targets
                ### Produce an image about actions and targets for logging
                if self.cfg.get('plot_actions_target', False):
                    if len(teach_mean_actions.shape) == 2:
                        predicted_actions = predicted_actions.unsqueeze(1)
                        teach_mean_actions = teach_mean_actions.unsqueeze(1)
                    fig_actions = plot_actions_vs_targets(actions=predicted_actions, target_actions=teach_mean_actions, batch_idx=0)
                else: fig_actions = math.nan

            else:
                last_eval_mean_rew, last_eval_std_rew, last_eval_ep_len = math.nan, math.nan, math.nan
                print(f"Epoch {epoch+1}/{epochs_train}, Loss: {epoch_loss:.4f}, Elapsed_time:{epoch_train_time-start_train_time:.2f}s")


            log_dict = {
                    "distill/learning_rate"       : float(self.optimizer.param_groups[0]["lr"] ), 
                    "distill/loss_total"        : float(epoch_loss),
                    "distill/mean_reward"       : float(last_eval_mean_rew),
                    "distill/mean_reward_std"   : float(last_eval_std_rew),
                    "distill/mean_ep_length"    : float(last_eval_ep_len),
                    # eval logs
                    "distill/mean_reward_eval"  : math.nan,
                    "distill/mean_reward_std_eval": math.nan,
                    "distill/mean_ep_length_eval" : math.nan,
                    ### log a figure of the actions
                    "distill_monitors/fig_actions" : fig_actions
                }
            if epochs_loss_mse > 0. : log_dict["distill_monitors/loss_mse"] = float(epochs_loss_mse)
            if epochs_loss_kl  > 0. : log_dict["distill_monitors/loss_kl"] = float(epochs_loss_kl)
            if epochs_loss_smooth > 0. : log_dict["distill_monitors/loss_smooth"] = float(epochs_loss_smooth)
            if epochs_loss_diff   > 0. : log_dict["distill_monitors/loss_diff"] = float(epochs_loss_diff)
            if epochs_loss_freq   > 0. : log_dict["distill_monitors/loss_freq"] = float(epochs_loss_freq)
            if n_batches_spike > 0:
                log_dict["distill_monitors/spike_rate"] = float(epochs_spike_rate / n_batches_spike)

            if self.cfg.get('monitor_state', False): 
                log_dict.update(monitors_dict)

                if actions_plot != None:
                    dict_rollout = {}
                    for a, act in enumerate(actions_plot):
                        fig_rollout = plot_actions_rollouts(act)
                        dict_rollout[f'distill_rollouts/rollout{a}'] = fig_rollout

                    log_dict.update(dict_rollout)

                if hidden_figs:
                    for key, fig in hidden_figs.items():
                        log_dict[f'distill_hidden/heatmap_{key}'] = fig

            self.logger.log_scalar(
                prune_invalid( log_dict ),
                step=self.epoch_counter,
            )


        # ======================
        # 6. Final Evaluation
        # ======================
        if os.path.exists(self.checkpoint_path):
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print("Best model loaded for final evaluation.")

        if not isinstance(self.model, MLP): self.model.reset_states(reset=True)
        if self.cfg.get('monitor_state', False):
            [reward_mean, reward_std], [mean_l, std_l], monitors_dict, actions_plot, monitor_collection = collect_monitors(self)
            hidden_figs = plot_hidden_activations_rollout(monitor_collection, heatmap=True)
        else:
            [reward_mean, reward_std], [mean_l, std_l] = evaluate_policy_masked(self.model, env=self.env_eval,
                                                            rram_noise=self.cfg.get('rram_noise', False),
                                                            return_agent_monitor=False)
            hidden_figs = None

        print(f"Final Eval: Reward={reward_mean:.1f}±{reward_std:.1f}, Length={mean_l:.2f} +/- {std_l:.2f}")

        log_dict = {
                "distill/learning_rate"     : math.nan,
                "distill/loss_total"        : math.nan,
                "distill/mean_reward"       : math.nan,
                "distill/mean_reward_std"   : math.nan,
                "distill/mean_ep_length"    : math.nan,
                # eval logs
                "distill/mean_reward_eval"  : float(reward_mean),
                "distill/mean_reward_std_eval": float(reward_std),
                "distill/mean_ep_length_eval" : float(mean_l),
            }
        
        log_dict.update(monitors_dict)
        if hidden_figs:
            for key, fig in hidden_figs.items():
                log_dict[f'distill_hidden/heatmap_{key}'] = fig

        self.logger.log_scalar(
            prune_invalid( log_dict ),
            step=self.epoch_counter+1,
        )

        return self.env, env_eval
