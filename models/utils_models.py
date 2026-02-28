import torch
import numpy as np

# Squashed Gaussian (Tanh) policy helpers
LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0
EPS = 1e-6


class SquashedGaussian:
    @staticmethod
    def sample_and_log_prob(mean: torch.Tensor, log_std: torch.Tensor):
        # clam to avoid instability
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        # sample with normal distribution
        normal = torch.distributions.Normal(mean, std)
        z = normal.rsample()
        # pass through tanh for smooth actions
        action = torch.tanh(z)
        # log prob with tanh correction
        log_prob = normal.log_prob(z) - torch.log(1.0 - action.pow(2) + EPS)
        log_prob = log_prob.sum(-1, keepdim=True)
        return action, log_prob

    @staticmethod
    def mode(mean: torch.Tensor):
        return torch.tanh(mean)
    

### the surrogate gradient for the LIF spiking function
class spiking_fn(torch.autograd.Function):
    """
    Compute surrogate gradient of the spike step function using
    box-car function similar to DECOLLE, Kaiser et al. (2020).
    """
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.gt(0).float()

    @staticmethod
    def backward(ctx, grad_spikes):
        (x,) = ctx.saved_tensors
        grad_x = grad_spikes.clone()
        grad_x[x <= -0.5] = 0
        grad_x[x > 0.5] = 0
        return grad_x
    

def rescale_actions(actions, amin, amax):
    """
    Linearly map actions from [-1, 1] to [amin, amax].
    Supports torch tensors or numpy arrays/scalars.
    """
    if torch.is_tensor(actions):
        amin_t = torch.as_tensor(amin, device=actions.device, dtype=actions.dtype)
        amax_t = torch.as_tensor(amax, device=actions.device, dtype=actions.dtype)
        return (actions + 1) * 0.5 * (amax_t - amin_t) + amin_t
    amin_arr = np.asarray(amin)
    amax_arr = np.asarray(amax)
    return (actions + 1) * 0.5 * (amax_arr - amin_arr) + amin_arr


class ZeroSuppress(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, q: float):
        # No ctx save needed because backward is pass-through
        w_th = torch.quantile(weights.abs(), q)
        return weights * (weights.abs() >= w_th).to(weights.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        # Straight-through estimator: pass incoming gradients unchanged
        return grad_output, None  # None for q (non-tensor)

def zero_suppress(weights: torch.Tensor, q: float) -> torch.Tensor:
    """
    Zeroes entries with magnitude below the q-quantile of |weights| with straight-through gradients.
    """
    return ZeroSuppress.apply(weights, q)


def zero_suppress_ann_params(model: torch.nn.Module, q: float) -> None:
    """
    In-place zero-suppress of all weight/bias params in model.ANN_models for MLP/RNN blocks.
    Uses the straight-through zero_suppress so gradients bypass the masking step.
    """

    if isinstance(model, torch.nn.ModuleDict):
        iterable = model.items()
    elif isinstance(model, (torch.nn.ModuleList, list, tuple)):
        iterable = enumerate(model)
    else:  # single module
        iterable = [(None, model)]

    for _, sub in iterable:
        if not isinstance(sub, (torch.nn.Linear, torch.nn.RNNBase)):
            continue
        with torch.no_grad():
            for name, param in sub.named_parameters():
                if param is None:
                    continue
                if "weight" in name or "bias" in name:
                    param.copy_(zero_suppress(param, q))
