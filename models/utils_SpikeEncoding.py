import math
import torch
import numpy as np
import gymnasium as gym
from typing import Any, Optional, Union
from .utils_models import spiking_fn 


### ONE-HOT population encoding
def one_hot_population_encoder( self, features: torch.Tensor,
    # pop_size: int = 8,
    # spikes_t: int = 1,
    # vmin: float = -3.0,
    # vmax: float = 3.0,
):
    """
    Encode input features in [-3, 3] using one-hot population encoding,
    and repeat across time dimension.

    Args:
        feature (Tensor): Input tensor of shape [B, I].
        pop_size (int): Number of neurons per feature dimension.
        vmin (float): Minimum value of the feature range.
        vmax (float): Maximum value of the feature range.
        spikes_t (int): Number of times to repeat the encoded spikes along a new time dimension.

    Returns:
        Tensor: One-hot encoded and time-repeated output of shape [spikes_t, B, I * pop_size].
    """
    B, I = features.shape
    # Normalize to [0, 1]
    normalized = (features - self.vmin) / (self.vmax - self.vmin)
    normalized = normalized.clamp(0, 1)

    # Map to index range
    indices = torch.round(normalized * (self.pop_size - 1)).long()  # [B, I]

    # One-hot encode
    pop_spikes = torch.zeros(B, I, self.pop_size, device=features.device)
    pop_spikes.scatter_(2, indices.unsqueeze(-1), 1.0)  # One-hot along last dim

    # Flatten to [B, I * pop_size]
    pop_spikes = pop_spikes.view(B, I * self.pop_size)

    # Repeat over time dimension [spikes_t, B, I * pop_size]
    pop_spikes = pop_spikes.unsqueeze(0).repeat(self.steps, 1, 1)

    return pop_spikes


### POPSAN population encoding
def popsan_population_encoder( self, features : torch.Tensor ):
    """
    :param obs: observation
    :param batch_size: batch size
    :return: pop_spikes

    from https://github.com/combra-lab/pop-spiking-deep-rl/blob/main/popsan_drl/popsan_sac/popsan.py
    Tang G. et al "Deep Reinforcement Learning with Population-Coded Spiking Neural Network for Continuous Control"
    PMLR 2020
    """
    device = features.device
    dtype = features.dtype
    batch_size = features.shape[0]
    obs = features.view(-1, self.obs_dim, 1) # [B, I, 1]
    # Receptive Field of encoder population has Gaussian Shape
    pop_act = torch.exp(-(1. / 2.) * (obs - self.mean).pow(2) / self.std.pow(2)).view(-1, self.encoder_neuron_num) # [B, I * pop_size]

    pop_volt = torch.zeros( (batch_size, self.encoder_neuron_num), device=device)

    pop_spikes = torch.zeros( (self.spike_ts, batch_size, self.encoder_neuron_num), device=device)

    # Generate Regular Spike Trains
    for step in range(self.spike_ts):
        pop_volt = pop_volt + pop_act
        pop_spikes[step] = self.pseudo_spike(pop_volt)
        pop_volt = pop_volt - pop_spikes[step] * self.ENCODER_REGULAR_VTH
    return pop_spikes


### DiffPOP population encoding
def diffpop_population_encoder(self, features: torch.Tensor):

    device = features.device
    dtype = features.dtype
    feat_dim = int(self.in_size * self.pop_size / 2)
    steps = self.steps

    ### input expansion
    if self.input_expansion == 'flat':
        features = features.unsqueeze(-1).expand(-1, -1, int(self.pop_size/2))
        features = features.reshape( -1, feat_dim )
    elif self.input_expansion == 'triangle':
        # TODO: parametrize min and max of the triangle
        m = -0.5
        M = +0.5
        features = features.unsqueeze(-1).expand(-1, -1, int(self.pop_size/2))
        ramp_idx = self.triangle_ramp
        if ramp_idx is None or ramp_idx.device != device:
            ramp_idx = torch.linspace(0, 1, int(self.pop_size/2), device=device)  # i / (P-1)
            ramp_idx = ramp_idx.view(1, 1, int(self.pop_size/2))
            self.triangle_ramp = ramp_idx
        # Compute ramp: shape [B, I, P]
        expanded = features + ramp_idx * (M - m) + m
        features = expanded.reshape( -1, feat_dim )
    elif self.input_expansion == 'gaussian': # TODO: code this!!
        features = features.unsqueeze(-1).expand(-1, -1, int(self.pop_size/2) )
        features = features.reshape( -1, feat_dim )

    batch_size = features.shape[0]
    features_pos = torch.nn.functional.relu(  features * self.weight_pos )
    features_neg = torch.nn.functional.relu( -(features * self.weight_neg ) )
    # initialize the states
    state_pos  = torch.zeros( (batch_size, int(self.in_size*self.pop_size/2)), device=self.device )
    state_neg  = torch.zeros( (batch_size, int(self.in_size*self.pop_size/2)), device=self.device )
    # initialize the outputs
    spikes_pos = torch.zeros( (self.steps, batch_size, int(self.in_size*self.pop_size/2)), device=self.device )
    spikes_neg = torch.zeros( (self.steps, batch_size, int(self.in_size*self.pop_size/2)), device=self.device )

    # for loop over time steps
    sp_pos = torch.zeros_like( state_pos )
    sp_neg = torch.zeros_like( state_neg )

    for t in range( steps ):
        # update states
        state_pos.add_(features_pos)
        state_neg.add_(features_neg).sub_(sp_neg * self.thr)

        # threshold states for spikes
        sp_pos = spiking_fn.apply( state_pos - self.thr )
        sp_neg = spiking_fn.apply( state_neg - self.thr )
        spikes_pos[t] = sp_pos
        spikes_neg[t] = sp_neg

        # reset after spike, TODO verify what happens with HARD RESET
        state_pos.sub_(sp_pos * self.thr)
        state_neg.sub_(sp_neg * self.thr)

    return torch.cat( (spikes_pos, spikes_neg), dim=-1 )


### RatePOP population encoding
def ratepop_population_encoding( self, features: torch.Tensor ):
    device = features.device
    dtype = features.dtype
    batch_size = features.shape[0]
    feat_dim = int(self.in_size*self.pop_size/2)
    steps = self.steps

    # expand input features to populations
    features = features.unsqueeze(-1).expand(-1, -1, int(self.pop_size/2))
    features = features.reshape( -1, int(self.in_size*self.pop_size/2) )

    # template for spike trains
    spikes_pos = torch.zeros( (steps, batch_size, 
                               int(self.in_size*self.pop_size/2)),
                                 device=device )
    spikes_neg = torch.zeros( (steps, batch_size, 
                               int(self.in_size*self.pop_size/2)), 
                                 device=device )

    # generate the samples according to the input probability
    ### NOTE: enverything is scaled to 3 because inputs are normalized to mean 0 and var of 1
    spike_prop_pos = torch.rand_like( spikes_pos ) * self.vmax
    spike_prop_neg = torch.rand_like( spikes_neg ) * self.vmax
    # generate spikes
    spikes_pos = ( torch.nn.functional.relu(features) > spike_prop_pos ).type( torch.float )
    spikes_neg = ( torch.nn.functional.relu(-features) > spike_prop_neg ).type( torch.float )

    return torch.cat( (spikes_pos, spikes_neg), dim=-1 )


### bypass encoding (no encoding)
def bypass_encoder( self, features: torch.Tensor ):
    # expand input features to populations
    features = features.unsqueeze(-1).expand(-1, -1, int(self.pop_size))
    features = features.reshape( -1, int(self.in_size*self.pop_size) )

    return features.repeat(self.steps, 1, 1) /2

    # return torch.cat( (torch.nn.functional.relu(features), torch.nn.functional.relu(-features)), dim=-1 )


### The Spike ENCODER class
__dict_encoder_fns__ = {
    'DiffPOP' : diffpop_population_encoder,
    'RatePOP' : ratepop_population_encoding,
    'POPSAN' : popsan_population_encoder,
    'OnehotPOP' : one_hot_population_encoder,
    'ByPass' : bypass_encoder,
}    
class SpikeEncoder( torch.nn.Module ):

    # list of all permitted encoder types
    list_encoder_type = ['DiffPOP', 
                         'RatePOP', 
                         'POPSAN', 
                         'OnehotPOP', 
                         'ByPass']
    # list input expansion types
    list_input_expansion = ['flat',
                            'triangle',
                            'gaussian']

    def __init__(self, 
                encoding_type : str = 'DiffPOP',
                encoding_delta : bool = False,
                input_expansion : str = 'flat',
                in_size     : int = 17,
                pop_size    : int = 4,
                steps       : int = 5,
                delta_init  : float = 0.25, # 0.2 or 0.5
                thr         : float = 1.0,
                mean_range  : list = [-3.0, +3.0],
                std         : float = math.sqrt(0.15),
                device      : str = 'cpu',
                *args, **kwargs ):
        super().__init__(*args, **kwargs)

        if encoding_type not in self.list_encoder_type:
            print( f'WARNING: you chose {encoding_type} as encoding, which is not supported. Using DiffPOP instead!' )
            encoding_type = 'DiffPOP'
        if input_expansion not in self.list_input_expansion:
            print(f'WARNING: you chose {input_expansion} as input expansion type, which is not supported. Using flat instead!')
            input_expansion = 'flat'

        self.encoding_type      = encoding_type
        self.encoding_delta     = encoding_delta
        self.input_expansion    = input_expansion
        self.in_size            = in_size
        self.steps              = steps
        self.device             = device
        self.thr                = thr
        self.vmin, self.vmax    = mean_range[0], mean_range[1]

        # correct pop_size if necessary
        assert pop_size >= 2, "ERROR, Decoder population size must be =>2 (larger or equal than 2)."
        if pop_size % 2 !=0 :
            print('WARNING, Decoder population is an odd number, rounding it to closest even number (out_pop = out_pop -1)')
            pop_size = pop_size - 1
            assert pop_size % 2 == 0, "ERROR, Decoder population is not an integer."
        self.pop_size = pop_size

        # cached ramp for triangle input expansion
        if self.input_expansion == 'triangle':
            ramp = torch.linspace(0, 1, int(self.pop_size/2), device=self.device)
            ramp = ramp.view(1, 1, int(self.pop_size/2))
            self.register_buffer("triangle_ramp", ramp)
        else: self.triangle_ramp = None

        if self.encoding_type != 'POPSAN':
            # split the population into two: positive and negative
            # multiplicative factors
            self.weight_pos = torch.nn.Parameter( torch.empty( int(in_size*pop_size/2), device=self.device ) )
            self.weight_neg = torch.nn.Parameter( torch.empty( int(in_size*pop_size/2), device=self.device ) )
            # init the params
            max_weight = (1+delta_init)#/(np.sqrt(pop_size/10))
            min_weight = (1-delta_init)#/(np.sqrt(pop_size/10))
            torch.nn.init.uniform_( self.weight_pos, min_weight, max_weight )
            torch.nn.init.uniform_( self.weight_neg, min_weight, max_weight )

        else: # this is the code from the POPSAN paper, from https://github.com/combra-lab/pop-spiking-deep-rl/blob/main/popsan_drl/popsan_ppo/popsan.py
            self.obs_dim = in_size
            self.pop_dim = pop_size
            self.encoder_neuron_num = in_size * pop_size
            self.spike_ts = steps
            self.pseudo_spike = spiking_fn.apply
            # Compute evenly distributed mean and variance
            tmp_mean = torch.zeros( (1, in_size, pop_size), device=self.device)
            delta_mean = (mean_range[1] - mean_range[0]) / (pop_size - 1)
            for num in range(pop_size):
                tmp_mean[0, :, num] = mean_range[0] + delta_mean * num
            tmp_std = torch.zeros( (1, in_size, pop_size), device=self.device ) + std
            self.mean = torch.nn.Parameter(tmp_mean).to(device=self.device)
            self.std = torch.nn.Parameter(tmp_std).to(device=self.device)
            self.ENCODER_REGULAR_VTH = 0.999

        # state for previous input (for the DiffPOP encoding type)
        self.previous_obs = None

        # define the function that will be used in the forward
        self.encoding_fn = __dict_encoder_fns__[encoding_type]

    def forward( self, features : torch.Tensor ):

        # get the device from inputs
        device = features.device

        # Use the difference between current and past observation
        ### features = obs(t) - obs(t-1)
        if self.encoding_delta: 
            if self.previous_obs is None or (self.previous_obs.shape != features.shape):
                # if previous obst are not defined (None), set them at zero
                self.previous_obs = torch.zeros_like( features, device=device )
            # features_tmp = copy.deepcopy( features ) ### probably slower
            features_tmp = features.detach().clone()
            features = features - self.previous_obs
            self.previous_obs = features_tmp

        # the function actually performing the spike encoding
        spikes_encoded = self.encoding_fn(self, features=features)
        
        # return the output spikes
        return spikes_encoded # shape: (T, B, I*pop_dim)


### The Spike DECODER class
class SpikeDecoder( torch.nn.Module ):
    '''
    Class to decode the action to pass to the environment, based on the SNN's output activity

    NOTE: spikes are only positive (0 or 1), so how do you compute negative actions?
    --> Will probably need a dedicated output for positive and negative actions
    actions[t] = freq_pos[t] - freq_neg[t]
    '''
    def __init__(self, 
                 decoding_type : str = 'RatePOP',
                 out_pop : int = 1, 
                 output_size : int = 6, 
                 rescale_factor:float = 1.25, # NOTE: it was 1 before
                 clip_actions:bool = False, 
                 device='cpu', 
                 *args, **kwargs ):
        super().__init__(*args, **kwargs)

        assert out_pop >= 2, "ERROR, Decoder population size must be =>2 (larger or equal than 2)."
        if out_pop % 2 !=0 :
            print('WARNING, Decoder population is an odd number, rounding it to closest even number (out_pop = out_pop -1)')
            out_pop = out_pop - 1
            assert out_pop % 2 == 0, "ERROR, Decoder population is not an integer."
        self.out_pop = out_pop
        self.out_pop_half = round(out_pop/2)
        self.output_size = output_size
        # self.rescale_factor = torch.nn.Parameter( torch.tensor(rescale_factor) )
        self.rescale_factor = rescale_factor
        self.clip_actions = clip_actions
        self.device = device

        self.decoding_type = decoding_type
        if decoding_type == "DiffPOP":
            # define the weigth for each output neuron (weight for the rate)
            self.weight = torch.nn.Parameter( torch.ones(out_pop*output_size, device=device) )
            self.bias   = torch.nn.Parameter( torch.zeros(output_size, device=device) )
        elif decoding_type == 'POPSAN':
            self.decoder = torch.nn.Conv1d( output_size, output_size, out_pop, groups=output_size, device=device )

    def forward( self, output_spikes ):
        # output_spikes: shape (T, B, O)
        assert output_spikes.shape[-1] == self.output_size * self.out_pop, f"ERROR: the output size does not match with the SpikeDecoder requirements, which is self.output_size * self.out_pop = {self.output_size * self.out_pop}"

        if self.decoding_type == 'POPSAN':
            # compute the output spike rates
            spike_rates = output_spikes.mean(0).view(-1, self.output_size, self.out_pop)
            actions = self.decoder( spike_rates ).view( -1, self.output_size )
            return actions

        # compute the output spike rates
        spike_rates = output_spikes.mean(0) * self.rescale_factor # mean ensures output in [-1,1], rescale_factor to bring it to any magnitude you want

        # apply the weighting if DiffPOP is selected
        if self.decoding_type == "DiffPOP":
            # spike_rates = spike_rates * torch.clamp( self.weight, 0., 3.)
            spike_rates = spike_rates * torch.clamp( self.weight, min=0., max=None)
            # spike_rates = spike_rates * self.weight

        # I am simply taking the first half of the output population - the second half... one could chose different combos!
        spike_rates_pos = spike_rates[:, :self.output_size * self.out_pop_half ].reshape( -1, self.output_size, self.out_pop_half ).mean(-1)
        spike_rates_neg = spike_rates[:, self.output_size * self.out_pop_half: ].reshape( -1, self.output_size, self.out_pop_half ).mean(-1)
        actions = spike_rates_pos - spike_rates_neg

        # adding the biases
        actions = actions + self.bias

        return actions 
        # if self.clip_actions:
        #     return torch.clamp( actions, -1, +1)
        # else:
        #     return actions
        

# DIFFERENTIAL INPUT CLASS
def compute_temporal_diff_input( self, features ):
    '''
    Function that computes the difference of the features[t] (input/state) compared to the
    previous values (features[t-1])
    $\Delta_f(t) = f(t) - f(t-1)$

    It does so by storing the previous feature values f(t-1) as "input_current", which
    acts as a buffer value for the next time step computation of the temporal difference.
    '''

    if self.input_current is None or (self.input_current.shape != features.shape): 
        self.input_current = features.detach()
    else: 
        features_old = features
        features = features - self.input_current
        self.input_current = features_old
    return features

    # TODO: extend this function to do the following
    # 1: binarize the feature differences larger than a threshold (delta_dm)
    # 2: [OPTIONAL] expand the delta-modulated features into binary population encoding
