from typing import Any, ClassVar, Optional, TypeVar, Union

import numpy as np
import torch as th
from gymnasium import spaces
from torch.nn import functional as F

# from stable_baselines3.common.buffers import ReplayBuffer
from policy_rl_training.utils_sac import ReplayBuffer
from stable_baselines3.common.noise import ActionNoise
from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm
from stable_baselines3.common.policies import BasePolicy, ContinuousCritic
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import get_parameters_by_name, polyak_update
from stable_baselines3.sac.policies import Actor, CnnPolicy, MlpPolicy, MultiInputPolicy, SACPolicy

# import Networks
from models.ANN_models import MLP, RNN
from models.SNN_models import SNN

# import custom logger
from utils.utils_logger import MultiLogger

SelfSAC = TypeVar("SelfSAC", bound="SAC")


class SAC(OffPolicyAlgorithm):
    """
    Soft Actor-Critic (SAC)
    Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,
    This implementation borrows code from original implementation (https://github.com/haarnoja/sac)
    from OpenAI Spinning Up (https://github.com/openai/spinningup), from the softlearning repo
    (https://github.com/rail-berkeley/softlearning/)
    and from Stable Baselines (https://github.com/hill-a/stable-baselines)
    Paper: https://arxiv.org/abs/1801.01290
    Introduction to SAC: https://spinningup.openai.com/en/latest/algorithms/sac.html

    Note: we use double q target and not value target as discussed
    in https://github.com/hill-a/stable-baselines/issues/270

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: learning rate for adam optimizer,
        the same learning rate will be used for all networks (Q-Values, Actor and Value function)
        it can be a function of the current progress remaining (from 1 to 0)
    :param buffer_size: size of the replay buffer
    :param learning_starts: how many steps of the model to collect transitions for before learning starts
    :param batch_size: Minibatch size for each gradient update
    :param tau: the soft update coefficient ("Polyak update", between 0 and 1)
    :param gamma: the discount factor
    :param train_freq: Update the model every ``train_freq`` steps. Alternatively pass a tuple of frequency and unit
        like ``(5, "step")`` or ``(2, "episode")``.
    :param gradient_steps: How many gradient steps to do after each rollout (see ``train_freq``)
        Set to ``-1`` means to do as many gradient steps as steps done in the environment
        during the rollout.
    :param action_noise: the action noise type (None by default), this can help
        for hard exploration problem. Cf common.noise for the different action noise type.
    :param replay_buffer_class: Replay buffer class to use (for instance ``HerReplayBuffer``).
        If ``None``, it will be automatically selected.
    :param replay_buffer_kwargs: Keyword arguments to pass to the replay buffer on creation.
    :param optimize_memory_usage: Enable a memory efficient variant of the replay buffer
        at a cost of more complexity.
        See https://github.com/DLR-RM/stable-baselines3/issues/37#issuecomment-637501195
    :param ent_coef: Entropy regularization coefficient. (Equivalent to
        inverse of reward scale in the original SAC paper.)  Controlling exploration/exploitation trade-off.
        Set it to 'auto' to learn it automatically (and 'auto_0.1' for using 0.1 as initial value)
    :param target_update_interval: update the target network every ``target_network_update_freq``
        gradient steps.
    :param target_entropy: target entropy when learning ``ent_coef`` (``ent_coef = 'auto'``)
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param use_sde_at_warmup: Whether to use gSDE instead of uniform sampling
        during the warm up phase (before learning starts)
    :param stats_window_size: Window size for the rollout logging, specifying the number of episodes to average
        the reported success rate, mean episode length, and mean reward over
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param policy_kwargs: additional arguments to be passed to the policy on creation. See :ref:`sac_policies`
    :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used), 2 for
        debug messages
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    """

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {
        "MlpPolicy": MlpPolicy,
        "CnnPolicy": CnnPolicy,
        "MultiInputPolicy": MultiInputPolicy,
    }
    policy: SACPolicy
    actor: Actor
    critic: ContinuousCritic
    critic_target: ContinuousCritic

    def __init__(
        self,
        policy: Union[str, type[SACPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 3e-4,
        buffer_size: int = 1_000_000,  # 1e6
        learning_starts: int = 100,
        batch_size: int = 256,
        tau: float = 0.005,
        gamma: float = 0.99,
        train_freq: Union[int, tuple[int, str]] = 1,
        gradient_steps: int = 1,
        action_noise: Optional[ActionNoise] = None,
        replay_buffer_class: Optional[type[ReplayBuffer]] = ReplayBuffer,
        replay_buffer_kwargs: Optional[dict[str, Any]] = None,
        optimize_memory_usage: bool = False,
        ent_coef: Union[str, float] = "auto",
        target_update_interval: int = 1,
        target_entropy: Union[str, float] = "auto",
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        use_sde_at_warmup: bool = False,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        # RNN args
        buffer_episodes: int = 5000,
        seq_len: int = 4, # 8
        burn_in: int = 0,
        # custom_logger
        custom_logger : Optional[MultiLogger] = None,
        training_phase : Optional[str] = 'train',
        # spike-rate regularization (for spiking actors)
        lambda_freq: float = 0.0,
        mean_freq: float = 0.0,
    ):
        super().__init__(
            policy,
            env,
            learning_rate,
            buffer_size,
            learning_starts,
            batch_size,
            tau,
            gamma,
            train_freq,
            gradient_steps,
            action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            use_sde_at_warmup=use_sde_at_warmup,
            optimize_memory_usage=optimize_memory_usage,
            supported_action_spaces=(spaces.Box,),
            support_multi_env=True,
        )

        self.target_entropy = target_entropy
        self.log_ent_coef = None  # type: Optional[th.Tensor]
        # Entropy coefficient / Entropy temperature
        # Inverse of the reward scale
        self.ent_coef = ent_coef
        self.target_update_interval = target_update_interval
        self.ent_coef_optimizer: Optional[th.optim.Adam] = None
        self.lambda_freq = float(lambda_freq)
        self.mean_freq = float(mean_freq)

        ### Register the observation and action dimensions
        if env is not None:
            self.obs_dim = env.observation_space.shape[0]
            self.act_dim = env.action_space.shape[0]

        # Register RNN params
        self.buffer_episodes = buffer_episodes
        self.seq_len = seq_len
        self.burn_in = burn_in

        if _init_setup_model:
            self._setup_model()

        # setup custom logger
        self.custom_logger = custom_logger
        self.training_phase = training_phase


    def _setup_model(self) -> None:
        super()._setup_model()
        self._create_aliases()
        # Running mean and running var
        self.batch_norm_stats = get_parameters_by_name(self.critic, ["running_"])
        self.batch_norm_stats_target = get_parameters_by_name(self.critic_target, ["running_"])
        # Target entropy is used when learning the entropy coefficient
        if self.target_entropy == "auto":
            # automatically set target entropy if needed
            self.target_entropy = float(-np.prod(self.env.action_space.shape).astype(np.float32))  # type: ignore
        else:
            # Force conversion
            # this will also throw an error for unexpected string
            self.target_entropy = float(self.target_entropy)

        # The entropy coefficient or entropy can be learned automatically
        # see Automating Entropy Adjustment for Maximum Entropy RL section
        # of https://arxiv.org/abs/1812.05905
        if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            init_value = 1.0
            if "_" in self.ent_coef:
                init_value = float(self.ent_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of ent_coef must be greater than 0"

            # Note: we optimize the log of the entropy coeff which is slightly different from the paper
            # as discussed in https://github.com/rail-berkeley/softlearning/issues/37
            self.log_ent_coef = th.log(th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.ent_coef_optimizer = th.optim.Adam([self.log_ent_coef], lr=self.lr_schedule(1))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.ent_coef_tensor = th.tensor(float(self.ent_coef), device=self.device)

    def _create_aliases(self) -> None:
        self.actor = self.policy.actor
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target

        ### Adding torch.compile for perormance
        self.actor = th.compile(self.actor, mode="reduce-overhead")
        self.critic = th.compile(self.critic, mode="reduce-overhead")
        self.critic_target = th.compile(self.critic_target, mode="reduce-overhead")


    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses, freq_losses, spike_rates = [], [], [], []

        for gradient_step in range(gradient_steps):

            # Stateless path: original SB3
            if not isinstance( self.policy.actor.mu_logstd_net, (RNN, SNN) ):
                outs_step = self.gradient_step(batch_size, gradient_step, ent_coef_losses, ent_coefs, actor_losses, critic_losses, freq_losses, spike_rates)
            else:
                outs_step = self.gradient_step_recurrent(batch_size, gradient_step, ent_coef_losses, ent_coefs, actor_losses, critic_losses, freq_losses, spike_rates)
            gradient_step, ent_coef_losses, ent_coefs, actor_losses, critic_losses, freq_losses, spike_rates = outs_step

        self._n_updates += gradient_steps

        # self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        # self.logger.record("train/ent_coef", np.mean(ent_coefs))
        # self.logger.record("train/actor_loss", np.mean(actor_losses))
        # self.logger.record("train/critic_loss", np.mean(critic_losses))
        # if len(ent_coef_losses) > 0:
        #     self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))

        # log into the custom logger
        if self.custom_logger is not None and (self._n_updates % 100 == 0):

            data_log = {
                f"{self.training_phase}/n_updates"      : self._n_updates,
                f"{self.training_phase}/ent_coef"       : np.mean(ent_coefs),
                f"{self.training_phase}/actor_loss"     : np.mean(actor_losses),
                f"{self.training_phase}/critic_loss"    : np.mean(critic_losses),
                f"{self.training_phase}/loss_freq"      : np.mean(freq_losses),
                f"{self.training_phase}/spike_rate"     : np.mean(spike_rates),
            }
            if len(ent_coef_losses) > 0: data_log[f"{self.training_phase}/ent_coef_loss"] = np.mean(ent_coef_losses)
            self.custom_logger.log_scalar( data_log, step=self.num_timesteps )

    def learn(
        self: SelfSAC,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 4,
        tb_log_name: str = "SAC",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfSAC:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params() + ["actor", "critic", "critic_target", "custom_logger"]  # noqa: RUF005

    def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer"]
        if self.ent_coef_optimizer is not None:
            saved_pytorch_variables = ["log_ent_coef"]
            state_dicts.append("ent_coef_optimizer")
        else:
            saved_pytorch_variables = ["ent_coef_tensor"]
        return state_dicts, saved_pytorch_variables



    def gradient_step(
            self,
            batch_size,
            gradient_step,
            ent_coef_losses, 
            ent_coefs,
            actor_losses, 
            critic_losses,
            freq_losses,
            spike_rates
            ):
        # Sample replay buffer
        replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)  # type: ignore[union-attr]

        # We need to sample because `log_std` may have changed between two gradient steps
        if self.use_sde:
            self.actor.reset_noise()

        # Action by the current actor for the sampled state
        actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
        log_prob = log_prob.reshape(-1, 1)

        ent_coef_loss = None
        if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
            # Important: detach the variable from the graph
            # so we don't change it with other losses
            # see https://github.com/rail-berkeley/softlearning/issues/60
            ent_coef = th.exp(self.log_ent_coef.detach())
            assert isinstance(self.target_entropy, float)
            ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
            ent_coef_losses.append(ent_coef_loss.item())
        else:
            ent_coef = self.ent_coef_tensor

        ent_coefs.append(ent_coef.item())

        # Optimize entropy coefficient, also called
        # entropy temperature or alpha in the paper
        if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
            self.ent_coef_optimizer.zero_grad()
            ent_coef_loss.backward()
            self.ent_coef_optimizer.step()

        with th.no_grad():
            # Select action according to policy
            next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
            # Compute the next Q values: min over all critics targets
            # next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
            # next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
            q1_t, q2_t = self.critic_target(replay_data.next_observations, next_actions)
            next_q_values = th.minimum(q1_t, q2_t)
            # add entropy term
            next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
            # td error + entropy term
            target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

        # Get current Q-values estimates for each critic network
        # using action from the replay buffer
        current_q_values = self.critic(replay_data.observations, replay_data.actions)

        # Compute critic loss
        critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
        assert isinstance(critic_loss, th.Tensor)  # for type checker
        critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

        # Optimize the critic
        self.critic.optimizer.zero_grad()
        critic_loss.backward()
        self.critic.optimizer.step()

        # Compute actor loss
        # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
        # Min over all critic networks
        # q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
        # min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
        q1_pi, q2_pi = self.critic(replay_data.observations, actions_pi)
        min_qf_pi = th.minimum(q1_pi, q2_pi)
        actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
        actor_losses.append(actor_loss.item())
        freq_losses.append(0.0)
        spike_rates.append(0.0)

        # # Optimize the actor
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        self.actor.optimizer.step()

        # Update target networks
        if gradient_step % self.target_update_interval == 0:
            polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
            # Copy running stats, see GH issue #996
            polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        return gradient_step, ent_coef_losses, ent_coefs, actor_losses, critic_losses, freq_losses, spike_rates


    def gradient_step_recurrent(
            self, batch_size, gradient_step, ent_coef_losses, ent_coefs, actor_losses, critic_losses, freq_losses, spike_rates
            ):
        replay_data = self.replay_buffer.sample_sequence(batch_size, seq_len=self.seq_len, env=self._vec_normalize_env)  # [T,B,...]
        obs_seq = replay_data.observations
        next_obs_seq = replay_data.next_observations
        rew_seq = replay_data.rewards
        done_seq = replay_data.dones

        T, B, _ = obs_seq.shape  # <-- correct order

        if self.use_sde:
            self.actor.reset_noise()

        actor_head = self.policy.actor.mu_logstd_net
        is_spiking_actor = isinstance(actor_head, (SNN))
        use_spike_reg = is_spiking_actor and (self.lambda_freq > 0.0)
        if is_spiking_actor:
            actor_head.spike_count = 0.0

        # ---- Actor on current obs (for actor loss) ----
        actions_pi_list, logp_list = [], []
        for t in range(T):
            obs_t = obs_seq[t]                    # [B, obs]
            a_t, logp_t = self.actor.action_log_prob(obs_t)   # each: [B, A], [B, 1]
            actions_pi_list.append(a_t)
            logp_list.append(logp_t.view(B, 1))

        actions_pi = th.stack(actions_pi_list, dim=0)   # [T, B, A]
        log_prob = th.stack(logp_list, dim=0)           # [T, B, 1]
        if is_spiking_actor:
            spike_rate_actor = actor_head.spike_count / max(T, 1)
            # Isolate regularization to current-obs actor pass only.
            actor_head.spike_count = 0.0
        else:
            spike_rate_actor = th.tensor(0.0, device=self.device)

        # ---- Entropy temperature ----
        ent_coef_loss = None
        if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
            ent_coef = th.exp(self.log_ent_coef.detach())
            assert isinstance(self.target_entropy, float)
            ent_coef_loss = -(self.log_ent_coef * (log_prob.detach() + self.target_entropy)).mean()
            ent_coef_losses.append(ent_coef_loss.item())
        else:
            ent_coef = self.ent_coef_tensor
        ent_coefs.append(float(ent_coef.item()))

        if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
            self.ent_coef_optimizer.zero_grad()
            ent_coef_loss.backward()
            self.ent_coef_optimizer.step()

        # ---- Target on next_obs (next action + next log prob) ----
        with th.no_grad():
            next_actions_list, next_logp_list = [], []
            for t in range(T):
                nobs_t = next_obs_seq[t]           # [B, obs]  <-- use next_obs
                na_t, nlogp_t = self.actor.action_log_prob(nobs_t)
                next_actions_list.append(na_t)
                next_logp_list.append(nlogp_t.view(B, 1))
            next_actions = th.stack(next_actions_list, dim=0)     # [T,B,A]
            next_log_prob = th.stack(next_logp_list, dim=0)       # [T,B,1]

            # Critic target (flatten time and batch)
            q1_t, q2_t = self.critic_target(
                next_obs_seq.reshape(T * B, -1), next_actions.reshape(T * B, -1)
            )
            next_q = th.min(q1_t, q2_t).view(T, B, 1)
            target_q = rew_seq + (1.0 - done_seq) * self.gamma * (next_q - ent_coef * next_log_prob)

        # ---- Critic update ----
        q1, q2 = self.critic(obs_seq.reshape(T * B, -1), replay_data.actions.reshape(T * B, -1))
        q1 = q1.view(T, B, 1); q2 = q2.view(T, B, 1)

        critic_loss = 0.5 * (F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q))
        critic_losses.append(float(critic_loss.item()))
        self.critic.optimizer.zero_grad()
        critic_loss.backward()
        self.critic.optimizer.step()

        # ---- Actor update ----
        q1_pi, q2_pi = self.critic(obs_seq.reshape(T * B, -1), actions_pi.reshape(T * B, -1))
        q_pi = th.min(q1_pi, q2_pi).view(T, B, 1)

        if use_spike_reg:
            loss_freq = self.lambda_freq * (spike_rate_actor - self.mean_freq) ** 2
            actor_head.spike_count = 0.0
        else:
            loss_freq = th.tensor(0.0, device=self.device)

        actor_loss = (ent_coef * log_prob - q_pi).mean() + loss_freq
        actor_losses.append(float(actor_loss.item()))
        freq_losses.append(float(loss_freq.item()))
        spike_rates.append(float(spike_rate_actor.item()))
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        self.actor.optimizer.step()

        # ---- Target update ----
        if gradient_step % self.target_update_interval == 0:
            polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
            polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        return gradient_step, ent_coef_losses, ent_coefs, actor_losses, critic_losses, freq_losses, spike_rates
