from typing import Optional, Union
from functools import partial

import copy
import math
import torch
import numpy as np
from torch import nn

### quantization functions
from .utils_quantization import LinearQuant, QNSTE, extract_quant_profiles

### import spike encoding functions
from .utils_SpikeEncoding import (
    one_hot_population_encoder, 
    ratepop_population_encoding, 
    popsan_population_encoder, 
    diffpop_population_encoder,
    bypass_encoder,
)
from .utils_SpikeEncoding import SpikeEncoder as SpikeEncoder_Differential
from .utils_SpikeEncoding import SpikeDecoder as SpikeDecoder_Sum
from .utils_SpikeEncoding import compute_temporal_diff_input

# Env type
from stable_baselines3.common.type_aliases import GymEnv

# rescaling action function and spiking function
from .utils_models import rescale_actions, spiking_fn

### masking utils
from .utils_input_masking import get_input_mask


class HardTanh_layer( torch.nn.Module ):
    def __init__( self, layer_dim, tau_mu:float=0.1, tau_sd:float=0.1, dt:float=0.05, 
                 thr:float=1., learn_alpha=True, device='cpu', clip_state:float = -0., #-1.,
                 quant_acts = None, quants_taus = None,
                 # dynamic syapses params
                 dyn_synapses:bool=False, tau_syn:float=0.05, tau_syn_sd:float=0.05,
                   ): 
        super().__init__()

    def forward( self, x ):

        return torch.nn.functional.hardtanh(x, min_val=0., max_val=1.)


### the single layer of IF neurons
class IF_layer( torch.nn.Module ):
    def __init__( self, layer_dim, tau_mu:float=0.1, tau_sd:float=0.1, dt:float=0.05, 
                 thr:float=1., learn_alpha=True, device='cpu', clip_state:float = -0., #-1.,
                 quant_acts = None, quants_taus = None,
                 # dynamic syapses params
                 dyn_synapses:bool=False, tau_syn:float=0.05, tau_syn_sd:float=0.05,
                   ): 
        super().__init__()
        self.dt = dt
        self.tau_mu = tau_mu
        self.tau_sd = tau_sd
        self.layer_dim = layer_dim
        self.thr = thr
        self.device = device
        self.learn_alpha = learn_alpha
        self.clip_state = clip_state
        self.dyn_synapses = dyn_synapses

        # initialize kwargs for activation (membrane voltage quantization)
        self.kwargs_quant_act = { 'levels':None, 'symmetric':False, 'cut':None, 'enable_quant':True, 'minmax':[-1, +1], 'sd_noise':None }
        if quant_acts is not None:
            assert isinstance(quant_acts, dict), "ERROR, quant_acts not passed as a dict"
            for key, val in quant_acts.items():
                if key in self.kwargs_quant_act:
                    self.kwargs_quant_act[key] = val
                else: print( f'WARNING: trying to force key {key} with value {val} to the time-constant quantization profile, but this key does not exist in the default option, it will be discarded' )
        else: self.kwargs_quant_act = None

        # initialize the state
        self.state = None
        if dyn_synapses: self.current = None
        self.spike = None
        
    def quantize_act( self ): # function to quantize the activation, i.e. the membrane voltage
        assert self.kwargs_quant_act is not None, "ERROR, calling the quantization of activation (vmem) while the quantization profile is None (not defined)"
        self.state = QNSTE.apply( self.state, self.kwargs_quant_act['levels'], self.kwargs_quant_act['symmetric'],
                                self.kwargs_quant_act['cut'], self.kwargs_quant_act['minmax'], self.kwargs_quant_act['sd_noise'] )
    
    def forward( self, x ):

        # initialize state (dims of x can vary, either [T, B, O] or [B, O], T time, B batch, O output dim)
        if self.state is None or self.state.shape != x.shape:
            self.state = torch.zeros_like( x )
            if self.dyn_synapses:
                self.current = torch.zeros_like( x )

        # initialize spikes (dims of x can vary, either [T, B, O] or [B, O], T time, B batch, O output dim)
        if self.spike is None or self.spike.shape != x.shape:
            self.spike = torch.zeros_like( x )


        if self.dyn_synapses:
            # recompute alpha
            alpha_syn = torch.exp( -self.dt / torch.clamp( self.tau_syn, 1e-8, 1. ) )
            # compute the synaptic kernel
            new_current = self.current * alpha_syn + x
            new_state = self.state + new_current
            # update current and state
            self.state = new_state
            self.current = new_current

        else:
            new_state = self.state + x
            self.state = new_state

        # spiking function
        new_spike = spiking_fn.apply( self.state - self.thr )
        self.spike = new_spike

        # perform the HARD reset
        reset_state = self.state * (1 - new_spike)
        self.state = reset_state

        # clip the state (on the negative side!) --> we don't want negative voltages on the chip
        if self.clip_state is not None and (self.clip_state < self.thr):
            self.state = torch.clamp(self.state, self.clip_state, None)

        # quantize the state if it's the case
        if self.kwargs_quant_act is not None:
            self.quantize_act()

        return new_spike
    
    def extra_repr(self) -> str:
        return f"N neurons={self.layer_dim}"
    

    
### the single layer of LIF neurons
class LIF_layer( torch.nn.Module ):
    def __init__( self, layer_dim, tau_mu:float=0.1, tau_sd:float=0.1, dt:float=0.05, 
                 thr:float=1., learn_alpha=True, device='cpu', clip_state:float = -1., #-1.,
                 quant_acts = None, quants_taus = None,
                 # dynamic syapses params
                 dyn_synapses:bool=False, tau_syn:float=0.05, tau_syn_sd:float=0.05,
                   ): 
        super().__init__()
        self.dt = dt
        self.tau_mu = tau_mu
        self.tau_sd = tau_sd
        self.layer_dim = layer_dim
        self.thr = thr
        self.device = device
        self.learn_alpha = learn_alpha
        self.clip_state = clip_state
        self.dyn_synapses = dyn_synapses

        # initialize kwargs for activation (membrane voltage quantization)
        self.kwargs_quant_act = { 'levels':None, 'symmetric':False, 'cut':None, 'enable_quant':True, 'minmax':[-1, +1], 'sd_noise':None }
        if quant_acts is not None:
            assert isinstance(quant_acts, dict), "ERROR, quant_acts not passed as a dict"
            for key, val in quant_acts.items():
                if key in self.kwargs_quant_act:
                    self.kwargs_quant_act[key] = val
                else: print( f'WARNING: trying to force key {key} with value {val} to the time-constant quantization profile, but this key does not exist in the default option, it will be discarded' )
        else: self.kwargs_quant_act = None

        # initialize kwargs for time constant (tau quantization)
        self.kwargs_quant_tau = { 'levels':None, 'symmetric':False, 'cut':None, 'enable_quant':True, 'minmax':[0.01, 0.25], 'sd_noise':None }
        if quants_taus is not None:
            assert isinstance(quants_taus, dict), "ERROR, quant_taus not passed as a dict"
            for key, val in quants_taus.items():
                if key in self.kwargs_quant_tau:
                    self.kwargs_quant_tau[key] = val
                else: print( f'WARNING: trying to force key {key} with value {val} to the time-constant quantization profile, but this key does not exist in the default option, it will be discarded' )
        else: self.kwargs_quant_tau = None

        # initialize the time constants in the layer
        if learn_alpha:
            # neuron time consts
            self.tau = torch.nn.Parameter( torch.empty( layer_dim, device=device ) )
            torch.nn.init.normal_( self.tau, tau_mu, tau_sd )
            if dyn_synapses:
                # synapse time consts
                self.tau_syn = torch.nn.Parameter( torch.empty( layer_dim, device=device ) )
                torch.nn.init.normal_( self.tau_syn, tau_syn, tau_syn_sd )
        else: 
            self.tau = torch.empty( layer_dim, device=device )
            torch.nn.init.normal_( self.tau, tau_mu, tau_sd )
            if dyn_synapses:
                # synapse time consts
                self.tau_syn = torch.empty( layer_dim, device=device )
                torch.nn.init.normal_( self.tau_syn, tau_syn, tau_syn_sd )

        # self.tau = torch.clamp( self.tau, 1e-5, None ) # clipping to avoid negative values

        # initialize the state
        self.state = None
        if dyn_synapses: self.current = None
        self.spike = None


    def quantize_tau( self ): # function to quantize the time constants
        assert self.kwargs_quant_tau is not None, "ERROR, calling the quantization of time constant while the quantization profile is None (not defined)"
        tau = QNSTE.apply( self.tau, self.kwargs_quant_tau['levels'], self.kwargs_quant_tau['symmetric'],
                                self.kwargs_quant_tau['cut'], self.kwargs_quant_tau['minmax'], self.kwargs_quant_tau['sd_noise'] )
        return tau
        
    def quantize_act( self ): # function to quantize the activation, i.e. the membrane voltage
        assert self.kwargs_quant_act is not None, "ERROR, calling the quantization of activation (vmem) while the quantization profile is None (not defined)"
        self.state = QNSTE.apply( self.state, self.kwargs_quant_act['levels'], self.kwargs_quant_act['symmetric'],
                                self.kwargs_quant_act['cut'], self.kwargs_quant_act['minmax'], self.kwargs_quant_act['sd_noise'] )
    
    def forward( self, x ):

        # initialize state (dims of x can vary, either [T, B, O] or [B, O], T time, B batch, O output dim)
        if self.state is None or self.state.shape != x.shape:
            self.state = torch.zeros_like( x )
            if self.dyn_synapses:
                self.current = torch.zeros_like( x )

        # initialize spikes (dims of x can vary, either [T, B, O] or [B, O], T time, B batch, O output dim)
        if self.spike is None or self.spike.shape != x.shape:
            self.spike = torch.zeros_like( x )

        # quantize taus if it's the case
        if self.kwargs_quant_tau is not None and (self.learn_alpha):
            tau = self.quantize_tau()
        else: tau = self.tau
        alpha = torch.exp( -self.dt / torch.clamp( tau, 1e-8, 1. ) )

        if self.dyn_synapses:
            # recompute alpha
            alpha_syn = torch.exp( -self.dt / torch.clamp( self.tau_syn, 1e-8, 1. ) )
            # compute the synaptic kernel
            new_current = self.current * alpha_syn + x
            new_state = self.state * alpha + new_current
            # update current and state
            self.state = new_state
            self.current = new_current

        else:
            new_state = self.state * alpha + x
            self.state = new_state

        # spiking function
        new_spike = spiking_fn.apply( self.state - self.thr )
        self.spike = new_spike

        # perform the HARD reset
        reset_state = self.state * (1 - new_spike)
        self.state = reset_state

        # clip the state (on the negative side!) --> we don't want negative voltages on the chip
        if self.clip_state is not None and (self.clip_state < self.thr):
            self.state = torch.clamp(self.state, self.clip_state, None)

        # quantize the state if it's the case
        if self.kwargs_quant_act is not None:
            self.quantize_act()

        return new_spike ### TODO: feed the spikes from the previous time step!! you likely don't want to do this
    
    def extra_repr(self) -> str:
        # return f"N neurons={self.layer_dim}, tau_mean={self.tau_mu}, tau_sd={self.tau_sd}, learn tau={self.learn_alpha}, quant_taus_levels={self.kwargs_quant_tau['levels']}, quant_acts sd_noise={self.kwargs_quant_act['sd_noise']}"
        return f"N neurons={self.layer_dim}, tau_mean={self.tau_mu}, tau_sd={self.tau_sd}, learn tau={self.learn_alpha}"
    


### the single layer of recurrently connected LIF neurons
class RLIF_layer( LIF_layer ):
    def __init__( self, layer_dim, tau_mu:float=0.1, tau_sd:float=0.1, dt:float=0.05, 
                 thr:float=1, learn_alpha=True, device='cpu', clip_state:float = -1,
                 quant_acts = None, quants_taus = None, 
                 weight_rec_mask = None, autotapse :bool = False,
                 quant_wrec = None,
                 # dynamic syapses params
                 dyn_synapses:bool=False, tau_syn:float=0.05, tau_syn_sd:float=0.05,
                   ):
        super().__init__(layer_dim=layer_dim, tau_mu=tau_mu, tau_sd=tau_sd, dt=dt,
                         thr=thr, learn_alpha=learn_alpha, device=device, clip_state=clip_state,
                         quant_acts=quant_acts, quants_taus=quants_taus,
                         dyn_synapses=dyn_synapses, tau_syn=tau_syn, tau_syn_sd=tau_syn_sd,
                         )
        
        self.autotapse = autotapse
        
        # initialize the recurrent weights
        self.weight = torch.nn.Parameter( torch.empty(layer_dim, layer_dim, device=device) )
        # torch.nn.init.kaiming_uniform_( self.weight ) ### NOTE: check initialiization, probably very crucial to performance
        torch.nn.init.xavier_uniform( self.weight ) ### NOTE: check initialiization, probably very crucial to performance
        # torch.nn.init.orthogonal_(self.weight, gain=1.0)
        self.weight.data /= 1.5


        # generate the recurrent weight mask
        if weight_rec_mask is not None:
            assert weight_rec_mask.shape == self.weight.shape, f"ERROR: Shape mismatch in RLIF_layer! The recurrent weight mask has shape {weight_rec_mask.shape}, the recurrent weight has shape {self.weight.shape}"
            self.weight_rec_mask = weight_rec_mask
            if autotapse == False:
                self.weight_rec_mask = self.weight_rec_mask - torch.eye( self.weight_rec_mask.shape[0], device=device ) * self.weight_rec_mask
        else:
            # self.weight_rec_mask = torch.ones([1], device=self.device)
            # self.weight_rec_mask = None
            self.weight_rec_mask = torch.ones_like(self.weight) - torch.eye( self.weight.shape[0], device=device )

        # initialize kwargs for time constant (tau quantization)
        self.kwargs_quant_wrec = { 'levels':None, 'symmetric':True, 'cut':None, 'enable_quant':True, 'minmax':None, 'sd_noise':None }
        if quant_wrec is not None:
            assert isinstance(quant_wrec, dict), "ERROR, quant_wrec not passed as a dict"
            for key, val in quant_wrec.items():
                if key in list(quant_wrec.keys()):
                    self.kwargs_quant_wrec[key] = val
                else: print( f'WARNING: trying to force key {key} with value {val} to the time-constant quantization profile, but this key does not exist in the default option, it will be discarded' )
        else: self.kwargs_quant_wrec = None
    
    def quantize_wrec( self ): # function to quantize the time constants
        assert self.kwargs_quant_wrec is not None, "ERROR, calling the quantization of recurrent weight while the quantization profile is None (not defined)"
        wrec = QNSTE.apply( self.weight, self.kwargs_quant_wrec['levels'], self.kwargs_quant_wrec['symmetric'],
                                self.kwargs_quant_wrec['cut'], self.kwargs_quant_wrec['minmax'], self.kwargs_quant_wrec['sd_noise'] )
        return wrec
    
    def forward( self, x ):

        # initialize state (dims of x can vary, either [T, B, O] or [B, O], T time, B batch, O output dim)
        if self.state is None or self.state.shape != x.shape:
            self.state = torch.zeros_like( x )
            if self.dyn_synapses:
                self.current = torch.zeros_like( x )

        # initialize spikes (dims of x can vary, either [T, B, O] or [B, O], T time, B batch, O output dim)
        if self.spike is None or self.spike.shape != x.shape:
            self.spike = torch.zeros_like( x )

        # quantize taus if it's the case
        if self.kwargs_quant_tau is not None and (self.learn_alpha):
            tau = self.quantize_tau()
        else: tau = self.tau
        alpha = torch.exp( -self.dt/  torch.clamp( tau, 1e-8, 1.0 ) )

        # quantize recurrent weights if it's the case
        if self.kwargs_quant_wrec is not None:
            wrec = self.quantize_wrec()
        else: wrec = self.weight

        if self.dyn_synapses:
            # recompute alpha
            alpha_syn = torch.exp( -self.dt/  torch.clamp( self.tau_syn, 1e-8, 1.0 ) )
            # compute the synaptic kernel
            if self.weight_rec_mask is not None:
                new_current = self.current * alpha_syn + x + torch.nn.functional.linear( self.spike, ( wrec * self.weight_rec_mask.T ) )
            else:
                new_current = self.current * alpha_syn + x + torch.nn.functional.linear( self.spike, wrec )
            # compute the state (reset will use current-step spikes below)
            new_state = self.state * alpha + new_current
            # update current
            self.current = new_current

        else:
            # update the state (reset will use current-step spikes below)
            new_state = self.state * alpha + x
            # add recurrent spikes from previous time step
            if self.weight_rec_mask is not None:
                new_state = new_state + torch.nn.functional.linear( self.spike, ( wrec * self.weight_rec_mask.T ) )
            else:
                new_state = new_state + torch.nn.functional.linear( self.spike, wrec )

        # spiking function
        new_spike = spiking_fn.apply( new_state - self.thr )
        self.spike = new_spike.detach()
        # perform the HARD reset
        reset_state = new_state * (1 - new_spike)
        self.state = reset_state

        # clip the state (on the negative side!) --> we don't want negative voltages on the chip
        if self.clip_state is not None and (self.clip_state < self.thr):
            self.state = torch.clamp(self.state, self.clip_state, None)

        # quantize the state if it's the case
        if self.kwargs_quant_act is not None:
            self.quantize_act()

        return new_spike ### TODO: feed the spikes from the previous time step!! you likely don't want to do this
    
    def extra_repr(self) -> str:
        # return f"N neurons={self.layer_dim}, tau_mean={self.tau_mu}, tau_sd={self.tau_sd}, learn tau={self.learn_alpha}, quant_taus_levels={self.kwargs_quant_tau['levels']}, quant_acts sd_noise={self.kwargs_quant_act['sd_noise']}"
        return f"N neurons={self.layer_dim}, tau_mean={self.tau_mu}, tau_sd={self.tau_sd}, learn tau={self.learn_alpha}"


# simple function to read the quantization profile for different layers in the SNN
def get_quant_profile( quant_profile, pi_layers_dims, net_arch, name = 'weight' ):

    if isinstance(quant_profile, dict):
        # check that 'pi' is a key
        assert 'pi' in quant_profile.keys(), "ERROR, 'pi' is not a key in the quant_profile dictionary"
        # check that quant_profile has the correct size
        assert len(quant_profile['pi']) == len(pi_layers_dims), f"ERROR: quantization profile for {name} has len of {len(quant_profile['pi'])}, while net_arch has len of {len(net_arch)}: quant_profile should be {len(net_arch)+1} long"
        # Note: if key is not specified, assume linear network
        pi_layers_quant = quant_profile.get("pi", [])  # quantization profile of the policy network
    elif isinstance( quant_profile, list ):
        # check that quant_profile has the correct size
        assert len(quant_profile) == len(pi_layers_dims), f"ERROR: quantization profile for {name} has len of {len(quant_profile)}, while net_arch has len of {len(net_arch)}: quant_profile should be {len(net_arch)+1} long"
        pi_layers_quant = quant_profile
    else:
        print( f"WARNING: quantization profile for {name} not passed as dict or list, setting it as None by default for all layers!" )
        pi_layers_quant = [None]*(len(pi_layers_dims))
    return pi_layers_quant


### The SNN class
class SNN( torch.nn.Module ):
    def __init__(self, 
                    in_size : int = 17,
                    net_arch : Union[list[int], dict[str, list[int]]] = None,
                    quant_arch : Union[list[int], dict[str, list[int]]] = None,
                    quant_acts : Union[list[int], dict[str, list[int]]] = None,
                    quant_taus : Union[list[int], dict[str, list[int]]] = None,
                    quant_input: int = None,
                    recurrent : bool = False,
                    out_size : int = 6,
                    tau_mean : float = 0.02,
                    tau_sd : float = 0.00,
                    tau_out : float = 0.02,
                    dt : float = 0.02,
                    learn_alpha : bool = False,
                    dyn_synapses : bool = False,
                    tau_syn : float = 0.05,
                    tau_syn_sd : float = 0.01,
                    bias : bool = False,
                    device : str = 'cpu',
                    differential_input=False,
                    log_std_init :float = -1, 
                    action_mode = 'continuous',
                    # params for the time-stepped version
                    steps :int = 5,
                    pop_size : int = 4,
                    pop_out  : int = 4,
                    encoding_type : str = 'DiffPOP',
                    decoding_type : str = 'DiffPOP',
                    encoding_delta : bool = False,
                    input_expansion : str = 'flat',
                    # argument to bypass initialization of the class (used in MOSAIC)
                    bypass_init = False,
                    env_id :str = 'HalfCheetah-v5',
                    mask_input_type :str = None,
                    reset_every_step :bool = False,
                    env : Union[GymEnv, str] = None,
                    *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.in_size = in_size
        self.net_arch = net_arch
        self.bias = bias
        self.recurrent = recurrent
        self.out_size = out_size
        self.tau_mean = tau_mean
        self.tau_sd = tau_sd
        self.tau_out = tau_out
        self.dt = dt
        self.action_mode = action_mode
        # dynamic synapses
        self.dyn_synapses = dyn_synapses
        self.tau_syn = tau_syn
        self.tau_syn_sd = tau_syn_sd
        self.learn_alpha = learn_alpha
        self.device = device
        self.differential_input = differential_input
        # params for the time-stepped version
        self.steps = steps
        # updating the dt, according to steps
        self.dt_env = dt
        self.dt = dt / steps
        # reset every step
        self.reset_every_step = reset_every_step

        
        # define the min and max action values
        if env is not None and hasattr(env, "action_space"):
            self.amin = env.action_space.low    # lower bound
            self.amax = env.action_space.high   # upper bound
            print(f'-- Policy action space reset to ({self.amin, self.amax})')
        else: self.amin, self.amax = -1, 1 # default to -1, 1

        # correct pop_size if necessary
        assert pop_size >= 2, "ERROR, Decoder population size must be =>2 (larger or equal than 2)."
        if pop_size % 2 !=0 :
            print('WARNING, Decoder population is an odd number, rounding it to closest even number (out_pop = out_pop -1)')
            pop_size = pop_size - 1
            assert pop_size % 2 == 0, "ERROR, Decoder population is not an integer."
        self.pop_size = pop_size
        
        # correct out_pop if necessary
        assert pop_out >= 2, "ERROR, Decoder population size must be =>2 (larger or equal than 2)."
        if pop_out % 2 !=0 :
            print('WARNING, Decoder population is an odd number, rounding it to closest even number (out_pop = out_pop -1)')
            pop_out = pop_out - 1
            assert pop_out % 2 == 0, "ERROR, Decoder population is not an integer."
        self.pop_out = pop_out

        # define the input encoder and output decoder
        self.encoder = SpikeEncoder_Differential( 
                                    encoding_type=encoding_type, encoding_delta=encoding_delta, input_expansion=input_expansion,
                                    in_size=self.in_size, pop_size=self.pop_size, steps=self.steps, device=self.device )
        self.decoder = SpikeDecoder_Sum( decoding_type=decoding_type, output_size=self.out_size, out_pop=self.pop_out, device=self.device )

        # redefine the SNN's output size (it might change in case the time-stepped execution is chosen)
        if isinstance( self.steps, int) and (self.steps > 1):
            self.out_size_pop = out_size * pop_out
            self.in_size_pop  = in_size * pop_size
        else:
            self.out_size_pop = out_size
            self.in_size_pop  = in_size
        
        # initialize input buffer
        self.input_current = None

        # add the input layer
        # device = get_device(device)
        policy_net: list[nn.Module] = []
        last_layer_dim_pi = self.in_size_pop

        # choose between LIF and recurrentLIF
        if self.recurrent:  activation_fn = RLIF_layer
        else:               activation_fn = LIF_layer
        activation_last = IF_layer

        # redefine linear
        if quant_arch is None:
            Linear = nn.Linear
        else: Linear = LinearQuant

        # Bypass init is used in Mosaic
        if not bypass_init:
            # save dimensions of layers in policy and value nets
            pi_layers_dims = []
            if isinstance(net_arch, dict):
                assert 'pi' in net_arch.keys(), "ERROR, 'pi' is not a key in the net_arch dictionary"
                # Note: if key is not specified, assume linear network
                pi_layers_dims = net_arch.get("pi", [])  # Layer sizes of the policy network
                ### add the action dim to policy
                pi_layers_dims.append( self.out_size_pop )
            else:
                pi_layers_dims = net_arch

            
                    
            # quantization profile for weights
            if quant_arch is not None:
                pi_layers_quant = extract_quant_profiles(quant_arch, 
                                                         n_hid=len(pi_layers_dims)-1, 
                                                         activation=False)
            else: pi_layers_quant = [None]*(len(pi_layers_dims))
            # quantization profile for activations
            if quant_acts is not None:
                pi_acts_quant = extract_quant_profiles(quant_acts, 
                                                       n_hid=len(pi_layers_dims)-1, 
                                                       activation=True)
            else: pi_acts_quant = [None]*(len(pi_layers_dims))
            # quantization profile for time constants TODO: uniformize to the other style
            pi_taus_quant   = get_quant_profile( quant_taus, pi_layers_dims, net_arch, name = 'time constant' )
            self.pi_taus_quant = pi_taus_quant # saved for later, used in the forward pass


            ### Input quantization
            if quant_input is not None:
                assert type(quant_input) == int, f"ERROR: input quantization must be and integer, received it as {type(quant_input)} instead"
                self.quant_input = int( quant_input )
            else:
                self.quant_input = None


            ### Composing the model with layers
            for curr_layer_dim, curr_layer_quant, curr_layer_quant_act, curr_layer_quant_taus in zip(pi_layers_dims, pi_layers_quant, pi_acts_quant, pi_taus_quant):

                # append the linear layer, it could be quantized linear
                if curr_layer_quant is None:
                    policy_net.append(Linear(last_layer_dim_pi, curr_layer_dim, bias=self.bias))
                else:
                    policy_net.append(Linear(last_layer_dim_pi, curr_layer_dim, **curr_layer_quant, bias=self.bias)) # adding the quantization kwargs

                # append the spiking activation functions if needed
                if curr_layer_dim == pi_layers_dims[-1]:
                    policy_net.append( activation_last( curr_layer_dim, tau_mu=self.tau_mean, tau_sd=self.tau_sd, 
                                                    dt=self.dt, thr=0.5, # thr=1.0, 
                                                    learn_alpha=self.learn_alpha, device=device,
                                                    quant_acts=curr_layer_quant_act, quants_taus=curr_layer_quant_taus,
                                                    dyn_synapses=self.dyn_synapses, tau_syn=self.tau_syn, tau_syn_sd=self.tau_syn_sd,
                                                      ))
                    
                elif (self.steps != 1):
                    policy_net.append( activation_fn( curr_layer_dim, tau_mu=self.tau_mean, tau_sd=self.tau_sd, 
                                                    dt=self.dt, thr=1, 
                                                    learn_alpha=self.learn_alpha, device=device,
                                                    quant_acts=curr_layer_quant_act, quants_taus=curr_layer_quant_taus,
                                                    dyn_synapses=self.dyn_synapses, tau_syn=self.tau_syn, tau_syn_sd=self.tau_syn_sd,
                                                      ))

                # update the dimention of the last layer
                last_layer_dim_pi = curr_layer_dim

            # pop the last arg of net_arch
            pi_layers_dims.pop()
            self.pi_layers_dims = pi_layers_dims

            # Save dim, used to create the distributions
            self.latent_dim_pi = last_layer_dim_pi

            # Create networks
            # If the list of layers is empty, the network will just act as an Identity module
            self.policy_net = nn.Sequential(*policy_net).to(device)

            # Input mask
            self.mask_input = get_input_mask( env_id, mask_input_type, in_size, self.device)

            # Spike count for Freq-regularization term
            self.spike_count = 0.

            # output layer to log_prob (for SAC and PPO)
            self.linear_to_std = Linear( pi_layers_dims[-1], out_size, bias=True )
            self.linear_to_std.bias.data.fill_(log_std_init)
            self.linear_to_std = self.linear_to_std.to(device)

            # dictionary with parameters
            self._original_weights = {
                    i: lay.weight.data.clone()
                    for i, lay in enumerate(self.policy_net)
                    if isinstance(lay, (torch.nn.Linear, LinearQuant, RLIF_layer))
                }
            if bias:
                self._original_biases = {
                    i: lay.bias.data.clone()
                    for i, lay in enumerate(self.policy_net)
                    if isinstance(lay, (torch.nn.Linear, LinearQuant))
                }



    def forward(self, features: torch.Tensor, 
                episode_starts: torch.Tensor = None, 
                return_states : bool = False,
                deterministic : bool = True,
                ) -> torch.Tensor:

        # applying the input mask
        if self.mask_input is not None:
            features = features * self.mask_input

        # reset the states according to episode_starts
        if episode_starts is not None and torch.any(episode_starts != 0):
            self.reset_states( episode_starts=episode_starts )

        if self.steps == 1: # TODO: remove this steps = 1 thing
            ### differential input
            if self.differential_input:
                features = compute_temporal_diff_input(self, features)

            ### TODO: for now quantization is applied to each entry of the batch
            if self.quant_input is not None:
                features = QNSTE.apply( features, self.quant_input, True, None, [-3,3], None )
            
            return self.policy_net(features)
        
        else:

            assert isinstance(self.steps, int) and self.steps > 0, f"ERROR, steps is {self.steps}, but it should be an integer equal to one or larger than 1"
            
            # reshape features if needed
            features, episode_starts = self.maybe_reshape_features(features, episode_starts)

            # compute differential inputs (possibly, delta-modulated)
            if self.differential_input:
                features = compute_temporal_diff_input(self, features)
            
            # encode the input observations into spikes
            spikes_in = self.encoder( features ) # shape (T, B, in_size*pop_in)

            # evolve the state of the net for t steps
            batch_size = features.shape[0]
            spikes_out = torch.zeros( ( self.steps, batch_size, self.out_size_pop ), device=self.device )
            # if not deterministic:
            spikes_out_prob = torch.zeros( ( self.steps, batch_size, self.pi_layers_dims[-1] ), device=self.device )

            if return_states: 
                states_net = {}
                for l in range(len(self.pi_layers_dims)+2): # +2 because of input and output
                    states_net[f'lay{l}'] = []
                l_monitor = 0
                states_net[f'lay{l_monitor}'] = spikes_in.clone().detach().cpu().numpy()

            # ### LOOP OVER STEPS
            # for t in range(self.steps):

            #     # evolve each layer individually to collect the spikes in the 
            #     x = spikes_in[t]

            #     # layer index for monitor
            #     l_monitor, l_spikes = 0, 0
            #     for l, lay in enumerate(self.policy_net):

            #         # calculation of log_prob
            #         # if not deterministic and l == len(self.policy_net) -2: 
            #         #     spikes_out_prob[t] = x
            #         if l == len(self.policy_net) -2: 
            #             spikes_out_prob[t] = x

            #         # calculation of standard policy network
            #         x = lay(x)

            #         # count the number of spikes
            #         if isinstance( lay, (LIF_layer, RLIF_layer, IF_layer) ): 
            #             self.spike_count += x.mean()
            #             l_spikes += 1

            #         # append states if selected
            #         if return_states: 
            #             if isinstance( lay, (LIF_layer, RLIF_layer, IF_layer) ):
            #                 l_monitor += 1
            #                 # states_net[f'lay{l_monitor}'].append( ((lay.state > lay.thr).type(torch.float)).clone().detach().cpu().numpy() )
            #                 # states_net[f'lay{l_monitor}'].append( (lay.state).clone().detach().cpu().numpy() )
            #                 states_net[f'lay{l_monitor}'].append( (lay.spike).clone().detach().cpu().numpy() )
            #     # register the output spikes
            #     spikes_out[t] = x


            ### LOOP OVER LAYER 
            # TODO: right above, I am looping over steps, and then looping over layer. Here below, I would like to write a code that loops over layers first and then over time steps. Please write this draft.
                        ### LOOP OVER LAYERS (then over steps)
            x = spikes_in
            l_monitor = 0
            l_spikes = 0
            spike_count_forward = 0.0
            penultimate_layer_idx = len(self.policy_net) - 2

            for l, lay in enumerate(self.policy_net):
                if l == penultimate_layer_idx:
                    spikes_out_prob.copy_(x)

                is_spiking_layer = isinstance(lay, (LIF_layer, RLIF_layer, IF_layer))
                if is_spiking_layer:
                    l_spikes += 1
                    if return_states:
                        l_monitor += 1
                        monitor_key = f'lay{l_monitor}'

                x_next = []
                for t in range(self.steps):
                    x_t = lay(x[t])
                    x_next.append(x_t)

                    if is_spiking_layer:
                        spike_count_forward += x_t.mean()
                        if return_states:
                            # states_net[monitor_key].append( ((lay.state > lay.thr).type(torch.float)).clone().detach().cpu().numpy() )
                            # states_net[monitor_key].append( (lay.state).clone().detach().cpu().numpy() )
                            states_net[monitor_key].append((lay.spike).clone().detach().cpu().numpy())

                x = torch.stack(x_next, dim=0)

            spikes_out.copy_(x)
            

            # normalize spike count for this forward call (mean rate over layers and steps)
            self.spike_count = self.spike_count + (spike_count_forward / (l_spikes * self.steps))

            # stack all tensors in the monitors
            if return_states:
                for l in range(len(self.pi_layers_dims)):
                    states_net[f'lay{l+1}'] = np.stack(states_net[f'lay{l+1}'])

            # decode the output actions from spikes
            actions = self.decoder( spikes_out ) # shape: (B, out_size)

            # computing the log_std for non-deterministic actions
            spikes_out_rates  = spikes_out_prob.mean(dim=0)
            log_std = self.linear_to_std( spikes_out_rates )

            # reset all states if selected
            if self.reset_every_step:
                self.reset_states(reset=True)

            if return_states:
                states_step = {
                    'spikes_encoder' : spikes_in.detach().cpu().numpy(),
                    'spikes_decoder' : spikes_out.detach().cpu().numpy(),
                    'states_net'     : states_net,
                    'observation'    : features.detach().cpu().numpy(),
                    'actions'        : actions.detach().cpu().numpy()
                }
                return actions, log_std, states_step
            else:
                return actions, log_std


    def maybe_reshape_features(self, features: torch.Tensor, episode_start: torch.Tensor):  
        '''
        Sometimes inputs come from a batch in shape [T, B, I]
        some other times, it's just a single observation... [I]
        this function makes input dims even: [T, B, I] in all cases
        '''
        # make feature 3D if it's 2D (unsueeze 1 time step at the front)
        if features.dim() == 1:            # (I,)  -> add T=1, B=1
            flag_single_t_step = True
            features = features.view( 1, -1)
            episode_start = torch.tensor([episode_start]).float()

        elif features.dim() == 2:          # (B, I) -> add T=1
            pass
            # flag_single_t_step = True
            # features = features.unsqueeze(0)   # (1, B, I)
        # elif features.dim() == 3:          # (T, B, I) already
        #     pass
        else:
            raise ValueError(f"features must be 1D/2D/3D, got shape {tuple(features.shape)}")
        return features, episode_start



    def reset_states( self, episode_starts: torch.Tensor = None, reset : bool = False, detach : bool = False ) -> torch.Tensor:
        # TODO: call the state as "rnn_state" to make it coherent with the RNN
        if isinstance(episode_starts, torch.Tensor): episode_starts = episode_starts.float()
        # scan through the layers
        for l, lay in enumerate( self.policy_net ):
            if isinstance( lay, (LIF_layer, RLIF_layer, IF_layer) ):
                if reset:
                    new_state = None
                    lay.state = new_state
                elif detach and (lay.state is not None):
                    same_state = lay.state.detach()
                    lay.state = same_state
                elif (lay.state is not None):
                    if episode_starts is None: episode_starts = torch.zeros_like(lay.state)
                    if lay.state.shape[0] == episode_starts.shape[0]:
                        new_state = lay.state * (1-episode_starts.unsqueeze(-1))
                        lay.state = new_state
        ### differential input
        if self.differential_input:
            self.input_current = None

        # reset spike_count
        self.spike_count = 0.

    ### RRAM noise for testing TODO: add read noise!
    def inject_RRAM_noise(self, std=0.05, mode="additive"):
        for i, lay in enumerate(self.policy_net):
            if isinstance(lay, (torch.nn.Linear, LinearQuant, RLIF_layer)):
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
            if isinstance(lay, (torch.nn.Linear, LinearQuant, RLIF_layer)):
                self._original_weights[i] = lay.weight.data.clone()
                if self.bias and not ( isinstance(lay, RLIF_layer) ):
                    self._original_biases[i] = lay.bias.data.clone()


    ### Reset the RRAM noise after testing
    def reset_weights(self):
        for i, lay in enumerate(self.policy_net):
            if isinstance(lay, (torch.nn.Linear, LinearQuant, RLIF_layer)):
                lay.weight.data.copy_(self._original_weights[i])
                if self.bias and not ( isinstance(lay, RLIF_layer) ):
                    lay.bias.data.copy_(self._original_bias[i])


    ### Predict function (used when testing)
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
            actions, _, recorded_states = self.forward( features, return_states=True, deterministic=True )
            if self.action_mode == 'discrete':
                actions = torch.argmax(actions, dim=-1).detach().numpy()
            elif self.action_mode == 'continuous':
                actions = torch.nn.functional.tanh(actions)
                actions = np.clip( actions.cpu().detach().numpy(), -1, 1 )
            return actions, state, recorded_states
        else:
            actions, _ = self.forward( features, deterministic=True )
            if self.action_mode == 'discrete':
                actions = torch.argmax(actions, dim=-1).detach().numpy()
            elif self.action_mode == 'continuous':
                actions = torch.nn.functional.tanh(actions)
                actions = np.clip( actions.cpu().detach().numpy(), -1, 1 )
            return actions, state
        
    
    def print_student_stats(self):
        # looping through the layers, printing the stats for each
        for l, lay in enumerate( self.policy_net ):
            if isinstance( lay, (LIF_layer, RLIF_layer) ):
                print( f'\t LIF Layer {l} mean tau: {lay.tau.mean().detach().item()*1e3:.2f}ms std: {lay.tau.std().detach().item()*1e3:.2f}ms' )
            elif isinstance(lay, (torch.nn.Linear, LinearQuant)):
                print( f'\t Linear Layer {l} mean W: {lay.weight.mean().detach().item():.4f} std: {lay.weight.std().detach().item():.4f}' )

