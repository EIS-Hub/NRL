# custom_sac_policies.py
from typing import Any, Optional, Union, Tuple
import torch as th
from torch import nn
from gymnasium import spaces

from stable_baselines3.common.distributions import (
    SquashedDiagGaussianDistribution,
    StateDependentNoiseDistribution,
)
from stable_baselines3.common.policies import BasePolicy, ContinuousCritic
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    FlattenExtractor,
    NatureCNN,
    create_mlp,
    get_actor_critic_arch,
)
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule

LOG_STD_MAX = 2
LOG_STD_MIN = -20


class Actor(BasePolicy):
    """
    Actor network (policy) for SAC with optional external mu/log_std head.

    If `mu_logstd_net` is provided, it must be an nn.Module that maps the actor latent
    to a tuple (mu, log_std). Sampling/log-probs remain in the distribution object.

    For gSDE: external mu is used, external log_std is ignored (SB3 behavior).
    """

    action_space: spaces.Box

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        net_arch: list[int],
        features_extractor: nn.Module,
        features_dim: int,
        activation_fn: type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        full_std: bool = True,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        normalize_images: bool = True,
        # NEW:
        mu_logstd_net: Optional[nn.Module] = None,
    ):
        super().__init__(
            observation_space,
            action_space,
            features_extractor=features_extractor,
            normalize_images=normalize_images,
            squash_output=True,
        )

        # Save to re-create
        self.use_sde = use_sde
        self.sde_features_extractor = None
        self.net_arch = net_arch
        self.features_dim = features_dim
        self.activation_fn = activation_fn
        self.log_std_init = log_std_init
        self.use_expln = use_expln
        self.full_std = full_std
        self.clip_mean = clip_mean

        self.mu_logstd_net = mu_logstd_net  # external module returning (mu, log_std) or None

        action_dim = get_action_dim(self.action_space)

        # Trunk
        latent_pi_net = create_mlp(features_dim, -1, net_arch, activation_fn)
        self.latent_pi = nn.Sequential(*latent_pi_net)
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else features_dim

        # Distribution + heads
        if self.use_sde:
            # gSDE keeps its own log_std parameterization; we can still use external mu
            self.action_dist = StateDependentNoiseDistribution(
                action_dim, full_std=full_std, use_expln=use_expln, learn_features=True, squash_output=True
            )
            # SB3 builds (mu, log_std) heads tied to gSDE distribution; we need a mu head unless external provided
            if self.mu_logstd_net is None:
                self.mu, self.log_std = self.action_dist.proba_distribution_net(
                    latent_dim=last_layer_dim, latent_sde_dim=last_layer_dim, log_std_init=log_std_init
                )
                if clip_mean > 0.0:
                    self.mu = nn.Sequential(self.mu, nn.Hardtanh(min_val=-clip_mean, max_val=clip_mean))
            else:
                # We will take mu from external; log_std comes from action_dist internals
                # Create a placeholder nn.Parameter for log_std as required by gSDE API
                # (SB3's StateDependentNoiseDistribution manages it via proba_distribution_net; we just expose it)
                _, self.log_std = self.action_dist.proba_distribution_net(
                    latent_dim=last_layer_dim, latent_sde_dim=last_layer_dim, log_std_init=log_std_init
                )
        else:
            # Standard squashed Gaussian
            self.action_dist = SquashedDiagGaussianDistribution(action_dim)  # type: ignore[assignment]
            if self.mu_logstd_net is None:
                # Default SB3 heads
                self.mu = nn.Linear(last_layer_dim, action_dim)
                self.log_std = nn.Linear(last_layer_dim, action_dim)  # type: ignore[assignment]
            else:
                # Heads come from external module
                self.mu = None
                self.log_std = None  # type: ignore[assignment]

                # delete the latent_pi network
                delattr(self, 'latent_pi')

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            dict(
                net_arch=self.net_arch,
                features_dim=self.features_dim,
                activation_fn=self.activation_fn,
                use_sde=self.use_sde,
                log_std_init=self.log_std_init,
                full_std=self.full_std,
                use_expln=self.use_expln,
                features_extractor=self.features_extractor,
                clip_mean=self.clip_mean,
                # NEW:
                mu_logstd_net=self.mu_logstd_net,
            )
        )
        return data

    def get_std(self) -> th.Tensor:
        msg = "get_std() is only available when using gSDE"
        assert isinstance(self.action_dist, StateDependentNoiseDistribution), msg
        return self.action_dist.get_std(self.log_std)

    def reset_noise(self, batch_size: int = 1) -> None:
        msg = "reset_noise() is only available when using gSDE"
        assert isinstance(self.action_dist, StateDependentNoiseDistribution), msg
        self.action_dist.sample_weights(self.log_std, batch_size=batch_size)

    # @th.no_grad()
    def _external_mu_logstd(self, latent: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """
        Calls the external module and returns (mu, log_std).
        """
        out = self.mu_logstd_net(latent)
        if isinstance(out, (tuple, list)) and len(out) == 2:
            mu, log_std = out
        else:
            raise ValueError(
                "mu_logstd_net must return a tuple (mu, log_std). "
                f"Got type={type(out)} and value={out}"
            )
        return mu, log_std

    def get_action_dist_params(self, obs: PyTorchObs) -> tuple[th.Tensor, th.Tensor, dict[str, th.Tensor]]:
        """
        Return mean, log_std (or gSDE log_std param), and kwargs for the distribution.
        """
        features = self.extract_features(obs, self.features_extractor)

        if self.mu_logstd_net is not None:
            mu, ext_log_std = self._external_mu_logstd(features)
            if self.use_sde:
                # gSDE: ignore external log_std, keep distribution-managed one
                return mu, self.log_std, dict(latent_sde=features)
            else:
                # clamp external log_std as SB3 does
                log_std = th.clamp(ext_log_std, LOG_STD_MIN, LOG_STD_MAX)
                return mu, log_std, {}

        # Default SB3 path
        latent_pi = self.latent_pi(features)
        mu = self.mu(latent_pi)
        if self.use_sde:
            return mu, self.log_std, dict(latent_sde=latent_pi)

        log_std = self.log_std(latent_pi)  # type: ignore[operator]
        log_std = th.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std, {}

    def forward(self, obs: PyTorchObs, deterministic: bool = False) -> th.Tensor:
        mean_actions, log_std, kwargs = self.get_action_dist_params(obs)
        # NOTE: sampling/squash remains fully inside the distribution (unchanged SB3 behavior)
        return self.action_dist.actions_from_params(mean_actions, log_std, deterministic=deterministic, **kwargs)

    def action_log_prob(self, obs: PyTorchObs) -> tuple[th.Tensor, th.Tensor]:
        mean_actions, log_std, kwargs = self.get_action_dist_params(obs)
        return self.action_dist.log_prob_from_params(mean_actions, log_std, **kwargs)
    
    # >>> NEW: satisfy BasePolicy’s abstract method
    def _predict(self, observation: PyTorchObs, deterministic: bool = False) -> th.Tensor:
        return self.forward(observation, deterministic=deterministic)


class SACPolicy(BasePolicy):
    """
    SAC policy with pluggable external actor head for (mu, log_std).
    Mirrors SB3's SACPolicy API so you can use it as a drop-in replacement.
    """

    actor: Actor
    critic: ContinuousCritic
    critic_target: ContinuousCritic

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[list[int], dict[str, list[int]]]] = None,
        activation_fn: type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        features_extractor_class: type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = False,
        # NEW passthrough in policy_kwargs:
        mu_logstd_net: Optional[nn.Module] = None,
    ):
        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            squash_output=True,
            normalize_images=normalize_images,
        )

        if net_arch is None:
            net_arch = [256, 256]

        actor_arch, critic_arch = get_actor_critic_arch(net_arch)

        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.net_args = {
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "net_arch": actor_arch,
            "activation_fn": self.activation_fn,
            "normalize_images": normalize_images,
        }
        self.actor_kwargs = self.net_args.copy()

        sde_kwargs = {
            "use_sde": use_sde,
            "log_std_init": log_std_init,
            "use_expln": use_expln,
            "clip_mean": clip_mean,
        }
        self.actor_kwargs.update(sde_kwargs)
        # NEW:
        self.actor_kwargs["mu_logstd_net"] = mu_logstd_net

        self.critic_kwargs = self.net_args.copy()
        self.critic_kwargs.update(
            {
                "n_critics": n_critics,
                "net_arch": critic_arch,
                "share_features_extractor": share_features_extractor,
            }
        )

        self.share_features_extractor = share_features_extractor
        self._build(lr_schedule)

    def _build(self, lr_schedule: Schedule) -> None:
        self.actor = self.make_actor()
        self.actor.optimizer = self.optimizer_class(
            self.actor.parameters(),
            lr=lr_schedule(1),  # type: ignore[call-arg]
            **self.optimizer_kwargs,
        )

        if self.share_features_extractor:
            self.critic = self.make_critic(features_extractor=self.actor.features_extractor)
            critic_parameters = [p for n, p in self.critic.named_parameters() if "features_extractor" not in n]
        else:
            self.critic = self.make_critic(features_extractor=None)
            critic_parameters = list(self.critic.parameters())

        self.critic_target = self.make_critic(features_extractor=None)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic.optimizer = self.optimizer_class(
            critic_parameters,
            lr=lr_schedule(1),  # type: ignore[call-arg]
            **self.optimizer_kwargs,
        )
        self.critic_target.set_training_mode(False)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            dict(
                net_arch=self.net_arch,
                activation_fn=self.net_args["activation_fn"],
                use_sde=self.actor_kwargs["use_sde"],
                log_std_init=self.actor_kwargs["log_std_init"],
                use_expln=self.actor_kwargs["use_expln"],
                clip_mean=self.actor_kwargs["clip_mean"],
                n_critics=self.critic_kwargs["n_critics"],
                lr_schedule=self._dummy_schedule,
                optimizer_class=self.optimizer_class,
                optimizer_kwargs=self.optimizer_kwargs,
                features_extractor_class=self.features_extractor_class,
                features_extractor_kwargs=self.features_extractor_kwargs,
                # NEW for serialization if needed:
                mu_logstd_net=self.actor_kwargs.get("mu_logstd_net", None),
            )
        )
        return data

    def reset_noise(self, batch_size: int = 1) -> None:
        self.actor.reset_noise(batch_size=batch_size)

    def make_actor(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> Actor:
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return Actor(**actor_kwargs).to(self.device)

    def make_critic(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> ContinuousCritic:
        critic_kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return ContinuousCritic(**critic_kwargs).to(self.device)

    def forward(self, obs: PyTorchObs, deterministic: bool = False) -> th.Tensor:
        return self._predict(obs, deterministic=deterministic)

    def _predict(self, observation: PyTorchObs, deterministic: bool = False) -> th.Tensor:
        return self.actor(observation, deterministic)

    def set_training_mode(self, mode: bool) -> None:
        self.actor.set_training_mode(mode)
        self.critic.set_training_mode(mode)
        self.training = mode


# Convenience aliases matching SB3 style
MlpPolicy = SACPolicy

class CnnPolicy(SACPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("features_extractor_class", NatureCNN)
        super().__init__(*args, **kwargs)

class MultiInputPolicy(SACPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("features_extractor_class", CombinedExtractor)
        super().__init__(*args, **kwargs)
