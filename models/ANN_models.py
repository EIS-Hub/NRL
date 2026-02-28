import torch
import numpy as np
import gymnasium as gym
from typing import Union, Optional

# import torch and some derivated methods
from torch import nn
from torch.nn import RNNBase
from torch import _VF, Tensor

# Env type
from stable_baselines3.common.type_aliases import GymEnv

# rescaling action function
from .utils_models import rescale_actions

# quantization utils
from .utils_quantization import LinearQuant, QNSTE, ActivationQuant
from .utils_quantization import extract_quant_profiles

# masking utils
from models.utils_input_masking import get_input_mask, mask_input_dict

# input temporal difference function
from models.utils_SpikeEncoding import compute_temporal_diff_input

# mypy: allow-untyped-decorators
# mypy: allow-untyped-defs

__all__ = [
    "RNNBase",
    "RNN",
    "LSTM",
    "GRU",
    "RNNCellBase",
    "RNNCell",
    "LSTMCell",
    "GRUCell",
]

# _rnn_impls = {
#     "RNN_TANH": _VF.rnn_tanh,
#     "RNN_RELU": _VF.rnn_relu,
# }

_rnn_cells = {
    "rnn" : torch.nn.RNN,
    "lstm" : torch.nn.LSTM,
    "gru" : torch.nn.GRU
}


class RNN( torch.nn.Module ):

    def __init__(self,
                in_size : int = 17,
                hidden_size : int = 128,
                num_layers : int = 2,
                out_size : int = 6,
                quant_input: int = None,
                bias : bool = True,
                rnn_type : str = 'rnn',
                device : str = 'cpu',
                differential_input=False,
                mask_input_tensor = None,
                log_std_init :float = -1,
                env_id :str = 'HalfCheetah-v5',
                mask_input_type :str = None,
                action_mode = 'continuous',
                env : Union[GymEnv, str] = None,
                
                 ):
        super(RNN, self).__init__()
        
        # save arguments
        self.in_size = in_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.out_size = out_size
        self.quant_input = quant_input
        self.bias = bias
        self.rnn_type = rnn_type
        self.device = device
        self.differential_input = differential_input
        self.action_mode = action_mode

        # define the min and max action values
        if env is not None and hasattr(env, "action_space"):
            self.amin = env.action_space.low    # lower bound
            self.amax = env.action_space.high   # upper bound
            print(f'-- Policy action space reset to ({self.amin, self.amax})')
        else: self.amin, self.amax = -1, 1 # default to -1, 1

        # input scaling factor
        # self.scale_input = nn.Parameter(torch.tensor(1.))
        self.scale_input = torch.tensor(1.)

        # define the policy net
        policy_net: list[nn.Module] = []
        
        # recurrent module
        assert rnn_type in _rnn_cells.keys(), f"ERROR: RNN cell not in {_rnn_cells.keys()}"
        rnn_kwargs = {'input_size':in_size, 'hidden_size': hidden_size, 'num_layers':num_layers,
                      'bias':bias, 'batch_first':False}
        if rnn_type == 'rnn': rnn_kwargs['nonlinearity'] = 'relu' #'relu'
        rnn = _rnn_cells[rnn_type]( **rnn_kwargs )
        self.rnn_state = None # initialize the RNN's hidden state
        policy_net.append(rnn)

        # readout module
        linear = torch.nn.Linear( hidden_size, out_size, bias=bias )
        policy_net.append(linear)

        # create policy
        # If the list of layers is empty, the network will just act as an Identity module
        self.policy_net = nn.Sequential(*policy_net).to(device)

        ### create the STD layer - for SAC and PPO training
        self.linear_to_std =  torch.nn.Linear( hidden_size, out_size, bias=bias )  # no quantization on this one!
        self.linear_to_std.bias.data.fill_(log_std_init)
        self.linear_to_std = self.linear_to_std.to(device)

        # initialize input buffer
        self.input_current = None

        # Masking the inputs
        # self.mask_input = mask_input_tensor
        self.mask_input = get_input_mask( env_id, mask_input_type, in_size, self.device)

    def _state_batch_size(self):
        if self.rnn_state is None:
            return None
        if self.rnn_type == 'lstm':
            # (num_layers, B, H)
            return self.rnn_state[0].size(1)
        else:
            # (num_layers, B, H)
            return self.rnn_state.size(1)

    def _maybe_reset_on_batch_change(self, B: int):
        sb = self._state_batch_size()
        if (sb is not None) and (sb != B):
            # Batch size changed (e.g., from train batch 256 to rollout batch 1) → clear state
            self.rnn_state = None

    def forward(self, features: torch.Tensor, episode_starts: torch.Tensor = None, 
                return_states : bool = False, deterministic : bool = False) -> torch.Tensor:
        
        # scale the input
        # features = features * self.scale_input
        
        # make feature 3D if it's 2D (unsueeze 1 time step at the front)
        if features.dim() == 1:            # (I,)  -> add T=1, B=1
            flag_single_t_step = True
            features = features.view(1, 1, -1)
        elif features.dim() == 2:          # (B, I) -> add T=1
            flag_single_t_step = True
            features = features.unsqueeze(0)   # (1, B, I)
        elif features.dim() == 3:          # (T, B, I) already
            pass
        else:
            raise ValueError(f"features must be 1D/2D/3D, got shape {tuple(features.shape)}")
        
        # Auto-reset when batch-size changed across calls (train vs rollout)
        T, B, _ = features.shape
        self._maybe_reset_on_batch_change(B)


        # mask input features
        if self.mask_input is not None:
            features = features * self.mask_input
        
        # episode_starts handling (supports (B,), (1,B), or (T,B)) TODO: replace this with the reset_state function
        if episode_starts is not None:
            # ensure bool on correct device
            episode_starts = episode_starts.to(features.device).to(torch.bool)

            if episode_starts.ndim == 1:
                # (B,)
                mask = (~episode_starts).view(1, B, 1).float()
            elif episode_starts.ndim == 2:
                if episode_starts.size(0) == T:
                    # (T,B) — we can only reset at t=0 safely outside the Torch RNN;
                    # for mid-sequence resets, caller should split sequences or call step-wise.
                    mask = (~episode_starts[0]).view(1, B, 1).float()
                elif episode_starts.size(0) == 1 and episode_starts.size(1) == B:
                    mask = (~episode_starts[0]).view(1, B, 1).float()
                else:
                    raise ValueError(f"episode_starts shape {episode_starts.shape} incompatible with features {features.shape}")
            else:
                raise ValueError(f"episode_starts must be (B,), (1,B) or (T,B), got {episode_starts.shape}")

            # Apply mask to hidden state (zero states where episodes start)
            if self.rnn_state is not None:
                if self.rnn_type == 'lstm':
                    h, c = self.rnn_state
                    h = h * mask
                    c = c * mask
                    self.rnn_state = (h, c)
                else:
                    self.rnn_state = self.rnn_state * mask

            # differential input reset if any env resets
            if self.differential_input and torch.any(episode_starts):
                self.input_current = None
        
        # quantize input
        if self.quant_input is not None:
                features = QNSTE.apply( features, self.quant_input, True, None, [-3,3], None )

        # differential input (delta mod)
        if self.differential_input:
            features = compute_temporal_diff_input(self, features)


        out_rnn, self.rnn_state = self.policy_net[0]( features, self.rnn_state ) # RNN
        actions = self.policy_net[1]( out_rnn ) # linear layer

        # execute the policy net
        # if features.shape[1] == 1:
        #     print(features, torch.argmax(actions, dim=-1))
            


        # Log prob calculation
        # if not deterministic:
        #     if self.rnn_type == 'lstm':
        #         last_h = self.rnn_state[0][-1]  # (B, H) from hidden
        #     else:
        #         last_h = self.rnn_state[-1]     # (B, H) from last layer
        #     log_std = self.linear_to_std(last_h)
        #     actions, log_prob = SquashedGaussian.sample_and_log_prob(actions, log_std)
        # else:
        #     actions, log_prob = SquashedGaussian.mode(actions), None

        if self.rnn_type == 'lstm':
            last_h = self.rnn_state[0][-1]  # (B, H) from hidden
        else:
            last_h = self.rnn_state[-1]     # (B, H) from last layer
        log_std = self.linear_to_std(last_h)
        log_prob = log_std
        

        if flag_single_t_step:
            actions = actions.squeeze(0)
            if not deterministic:
                log_prob = log_prob.squeeze(0)

        if return_states:
            states_net = {}
            for l in range(self.num_layers+2): # +2 because of input and output
                states_net[f'lay{l}'] = []
                if l == 0: states_net[f'lay{l}'].append( features.detach().cpu().numpy() )
                elif l == self.num_layers+1 : states_net[f'lay{l}'].append( actions.detach().cpu().numpy() )
                else:
                    if self.rnn_type == 'lstm':
                        h, _ = self.rnn_state
                        states_net[f'lay{l}'].append( h[l-1].detach().cpu().numpy() )
                    else:
                        states_net[f'lay{l}'].append( self.rnn_state[l-1].detach().cpu().numpy() )

            states_step = {
                'spikes_encoder' : np.array([]),
                'spikes_decoder' : np.array([]),
                'states_net'     : states_net,
                'observation'    : features.detach().cpu().numpy(),
                'actions'        : actions.detach().cpu().numpy()
            }
            return actions, log_prob, states_step
        else:
            return actions, log_prob


    def reset_states(self, episode_starts: torch.Tensor = None, reset: bool = False, detach: bool = False):
        if reset or (self.rnn_state is None):
            self.rnn_state = None
        else:
            if episode_starts is not None and self.rnn_state is not None:
                # normalize to (B,) bool
                if episode_starts.ndim == 2 and episode_starts.size(0) > 1:
                    episode_starts = episode_starts[0]
                if episode_starts.ndim == 2 and episode_starts.size(0) == 1:
                    episode_starts = episode_starts[0]
                episode_starts = episode_starts.to(torch.bool)

                # (1,B,1) broadcast over (L,B,H)
                mask = (~episode_starts).view(1, -1, 1).float()
                if self.rnn_type == 'lstm':
                    h, c = self.rnn_state
                    h = h * mask
                    c = c * mask
                    self.rnn_state = (h, c)
                else:
                    self.rnn_state = self.rnn_state * mask

        if detach and self.rnn_state is not None:
            if self.rnn_type == 'lstm':
                h, c = self.rnn_state
                self.rnn_state = (h.detach(), c.detach())
            else:
                self.rnn_state = self.rnn_state.detach()

        if self.differential_input:
            self.input_current = None


    def predict(self, 
                observation     : torch.Tensor, 
                state           : torch.Tensor = None,
                episode_start   : torch.Tensor = None,
                deterministic   : bool = True,
                record_states   : bool = False,
                ) -> torch.Tensor:

        # actions = self.policy_net(torch.tensor(observation, device=self.device), episode_start).detach().numpy()
        features = observation.to(self.device) if isinstance(observation, torch.Tensor) else torch.tensor(observation, device=self.device)
        if record_states: # TODO: remove this flag and different output lengths...
            actions, _, recorded_states = self.forward( features, return_states=True, deterministic=deterministic )
            if self.action_mode == 'discrete':
                actions = torch.argmax(actions, dim=-1).detach().numpy()
            elif self.action_mode == 'continuous':
                actions = torch.nn.functional.tanh(actions)
                actions = rescale_actions( actions, self.amin, self.amax ).cpu().detach().numpy()
                # actions = np.clip( actions.cpu().detach().numpy(), self.amin, self.amax )
            else:
                raise ValueError('self.action_mode not in (disccrete, continuous)')
            return actions, state, recorded_states
        else:
            actions, _ = self.forward( features, deterministic=deterministic )
            if self.action_mode == 'discrete':
                actions = torch.argmax(actions, dim=-1).detach().numpy()
            elif self.action_mode == 'continuous':
                actions = torch.nn.functional.tanh(actions)
                actions = rescale_actions( actions, self.amin, self.amax ).cpu().detach().numpy()
                # actions = np.clip( actions.cpu().detach().numpy(), self.amin, self.amax )
            else:
                raise ValueError('self.action_mode not in (disccrete, continuous)')
            return actions, state


__act_fn_dict__ = {
            'tanh' : nn.Tanh,
            'relu' : nn.ReLU,
            'gelu' : nn.GELU,
            'sigmoid' : nn.Sigmoid
        } 

class MLP(torch.nn.Module):
    def __init__(self,
                in_size : int = 17,
                net_arch : Union[list[int], dict[str, list[int]]] = {'pi': [256,256]},
                quant_arch : Union[list[int], dict[str, list[int]]] = None,
                quant_acts : Union[list[int], dict[str, list[int]]] = None,
                out_size : int = 6,
                quant_input: int = None,
                bias : bool = True,
                activation_fn : str = 'relu',
                device : str = 'cpu',
                differential_input=False,    
                mask_input_tensor = None,    
                log_std_init :float = -1,
                env_id :str = 'HalfCheetah-v5',
                mask_input_type :str = None,
                action_mode :str = 'continuous',
                env : Union[GymEnv, str] = None,
                 ):
        super(MLP, self).__init__()

        # save arguments
        self.in_size = in_size
        self.net_arch = net_arch
        self.out_size = out_size
        self.quant_arch = quant_arch
        self.quant_acts = quant_acts
        self.quant_input = quant_input
        self.bias = bias
        self.activation_fn = activation_fn
        self.device = device
        self.differential_input = differential_input
        self.action_mode = action_mode

        # define the min and max action values
        if env is not None and hasattr(env, "action_space"):
            self.amin = env.action_space.low    # lower bound
            self.amax = env.action_space.high   # upper bound
            print(f'-- Policy action space reset to ({self.amin, self.amax})')
        else: self.amin, self.amax = -1, 1 # default to -1, 1


        # redefine linear
        if quant_arch is None:
            Linear = nn.Linear
        else: Linear = LinearQuant

        # define the activation function
        if activation_fn not in __act_fn_dict__.keys():
            print(f'WARNING, Activation function passed to MLP as {activation_fn}, not in { __act_fn_dict__.keys()}')
            print(f'-- Setting the MLP activation function as tanh by default')
            act_fn = nn.Tanh
        else: act_fn = __act_fn_dict__[activation_fn]()

        # network hidden layer sizes
        if isinstance(net_arch, dict):
            # Note: if key is not specified, assume linear network
            pi_layers_dims = net_arch.get("pi", [])  # Layer sizes of the policy network
            pi_layers_dims.append(out_size)

        # assert that quant_arch and quant_acts have the right sizes
        if quant_arch is not None:
            quant_arch_cfgs = extract_quant_profiles(quant_arch, n_hid=len(pi_layers_dims)-1, activation=True)
        if quant_acts is not None:
            quant_acts_cfgs = extract_quant_profiles(quant_acts, n_hid=len(pi_layers_dims)-1, activation=True)

        # define the policy net
        policy_net: list[nn.Module] = []

        # construct the network
        last_lay_dim = in_size
        for l, curr_lay_dim in enumerate( pi_layers_dims ):

            # linear layer
            if quant_arch is not None: 
                quant_cfg = quant_arch_cfgs[l]
            else: quant_cfg = {}
            policy_net.append( Linear( last_lay_dim, curr_lay_dim, bias=bias, **quant_cfg ) )

            # activation function
            if l != len(pi_layers_dims)-1: # not on the last layer
                policy_net.append( act_fn )

            # activation noise/quant
            if quant_acts is not None:
                quant_acts_cfg = quant_acts_cfgs[l]
                policy_net.append( ActivationQuant( **quant_acts_cfg ) )
                self.activation_quant_used = True
            else: self.activation_quant_used = False

            # update last layer dim
            last_lay_dim = curr_lay_dim

        # create policy
        # If the list of layers is empty, the network will just act as an Identity module
        self.policy_net = nn.Sequential(*policy_net).to(device)

        ### create the STD layer - for SAC and PPO training
        # flag for returning std (used for custom SAC/PPO training)
        self.deterministic = False # false by default, enabled to true when training with SAC/PPO
        # add a layer for std (used for )
        self.linear_to_std =  Linear( pi_layers_dims[-2], pi_layers_dims[-1], bias=True )  # no quantization on this one!
        self.linear_to_std.bias.data.fill_(log_std_init)
        self.linear_to_std = self.linear_to_std.to(device)

        # initialize input buffer
        self.input_current = None

        # Masking the inputs
        # self.mask_input = mask_input_tensor
        self.mask_input = get_input_mask( env_id, mask_input_type, in_size, self.device )

        # dictionary with parameters
        self._original_weights = {
                i: lay.weight.data.clone()
                for i, lay in enumerate(self.policy_net)
                if isinstance(lay, (torch.nn.Linear, LinearQuant))
            }
        if bias:
            self._original_biases = {
                i: lay.bias.data.clone()
                for i, lay in enumerate(self.policy_net)
                if isinstance(lay, (torch.nn.Linear, LinearQuant))
            }

        # pop the last arg of net_arch
        pi_layers_dims.pop()
            

    def forward(self, features: torch.Tensor, episode_starts: torch.Tensor = None, 
                return_states : bool = False, deterministic: bool = False) -> torch.Tensor:
        
        # mask input features
        if self.mask_input is not None:
            features = features * self.mask_input
        
        # quantize input
        if self.quant_input is not None:
                features = QNSTE.apply( features, self.quant_input, True, None, [-3,3], None )

        # differential input (delta mod)
        if self.differential_input:
            features = compute_temporal_diff_input(self, features)

        # run the MLP layer by layer
        x = features
        states = {}
        l_monitor = 0
        states[f'lay{l_monitor}'] = features.detach().cpu().numpy()

        idx_linear_std = -2 if self.activation_quant_used else -1
        for l, lay in enumerate(self.policy_net):

            # the log_std layer in the output
            if l == len(self.policy_net) + idx_linear_std:
                log_std = self.linear_to_std(x)

            # just the next layer in policy_network
            x = lay(x)

            if return_states and isinstance( lay, tuple(__act_fn_dict__.values()) ):
                l_monitor += 1
                states[f'lay{l_monitor}'] = x.detach().cpu().numpy()

        
        # if deterministic:
        #     actions, log_prob = SquashedGaussian.mode(x), None
        # else:
        #     actions, log_prob = SquashedGaussian.sample_and_log_prob(x, log_std)

        actions = x

        if return_states:
            states[f'lay{l_monitor+1}'] = x.detach().cpu().numpy()
            states_step = {
                    'spikes_encoder' : np.array([]),
                    'spikes_decoder' : np.array([]),
                    'states_net'     : states,
                    'observation'    : features.detach().cpu().numpy(),
                    'actions'        : actions.detach().cpu().numpy()
                }
            return actions, log_std, states_step
        else:
            return actions, log_std
        

    def action_log_prob(self, obs: torch.tensor):
        return self.forward( features=obs, deterministic=False )


    def reset_states( self, episode_starts: torch.Tensor = None, reset : bool = False, detach : bool = False ) -> torch.Tensor:
            
        print('WARNING: resetting the state of an MLP, but the MLP has no persistant hidden state!')

        ### differential input
        if self.differential_input:
            self.input_current = None


    ### RRAM noise for testing
    def inject_RRAM_noise(self, std=0.05, mode="additive"):
        for i, lay in enumerate(self.policy_net):
            if isinstance(lay, (torch.nn.Linear, LinearQuant)):
                w = lay.weight.data
                if mode == "additive":
                    noise = torch.randn_like(w) * std
                    w += noise
                elif mode == "multiplicative":
                    noise = torch.randn_like(w) * std
                    w *= (1.0 + noise)
                else:
                    raise ValueError(f"Unknown noise mode: {mode}")
                
            if self.bias:
                b = lay.bias.data
                if mode == "additive":
                    noise = torch.randn_like(b) * std
                    b += noise
                elif mode == "multiplicative":
                    noise = torch.randn_like(b) * std
                    b *= (1.0 + noise)
                else:
                    raise ValueError(f"Unknown noise mode: {mode}")
                

    ### Update the weight dictionary (used for RRAM-noise injection)
    def update_original_weights(self):
        """Update the stored original weights to current trained weights."""
        for i, lay in enumerate(self.policy_net):
            if isinstance(lay, (torch.nn.Linear, LinearQuant)):
                self._original_weights[i] = lay.weight.data.clone()


    ### Reset the RRAM noise after testing
    def reset_weights(self):
        for i, lay in enumerate(self.policy_net):
            if isinstance(lay, (torch.nn.Linear, LinearQuant)):
                lay.weight.data.copy_(self._original_weights[i])
                if self.bias:
                    lay.bias.data.copy_(self._original_bias[i])


    def predict(self, 
                observation     : torch.Tensor, 
                state           : torch.Tensor = None,
                episode_start   : torch.Tensor = None,
                deterministic   : bool = True,
                record_states   : bool = False,
                ) -> torch.Tensor:

        # actions = self.policy_net(torch.tensor(observation, device=self.device), episode_start).detach().numpy()
        features = observation.to(self.device) if isinstance(observation, torch.Tensor) else torch.tensor(observation, device=self.device)
        if record_states:
            actions, _, recorded_states = self.forward( features, return_states=True, deterministic=deterministic )
            if self.action_mode == 'discrete':
                actions = torch.argmax(actions, dim=-1).detach().numpy()
            elif self.action_mode == 'continuous':
                actions = torch.nn.functional.tanh(actions)
                actions = rescale_actions( actions, self.amin, self.amax ).cpu().detach().numpy()
            else:
                raise ValueError('self.action_mode not in (disccrete, continuous)')
            return actions, state, recorded_states
        else:
            actions, _ = self.forward( features, deterministic=deterministic )
            if self.action_mode == 'discrete':
                actions = torch.argmax(actions, dim=-1).detach().numpy()
            elif self.action_mode == 'continuous':
                actions = torch.nn.functional.tanh(actions)
                actions = rescale_actions( actions, self.amin, self.amax ).cpu().detach().numpy()
            else:
                raise ValueError('self.action_mode not in (disccrete, continuous)')
            return actions, state
