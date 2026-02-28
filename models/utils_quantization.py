import torch
import torch.nn as nn
import numpy as np
import math
from functools import partial

# the zero suppression function
from models.utils_models import zero_suppress


__quant_args__ = [
    'levels', 'fake_quant', 
    'symmetric', 'cut', 
    'enable_quant', 'minmax', 
    'sd_noise', 'q_suppress'
]

# TODO function that takes the quantization configuration
# and returns the list of quantization configs per layer
def extract_quant_profiles( quant_cfg, n_hid=2, activation=False ):
    '''
    Extracting the configuration for quantization in activation or parameters.
    
    :param quant_cfg: the configuration for the quantization
    :n_hid: number of hidden layers

    Flow:
    - if quant_cfg is None --> return None
    - if quant_cfg is a list:
        build a config per layer with the arguments from the list
    - if quant_cfg

    '''

    # remove non-valid args
    def remove_invalid_args( quant_cfg ):
        '''
        check that elements in the list/dict conform with the argument template, 
        prune the non-conforming elements 
        '''
        for item in list(quant_cfg.keys()):
            if item not in __quant_args__:
                _ = quant_cfg.pop(item)
        return quant_cfg
    
    def process_config_list( quant_cfg, n_hid, activation ):
        quant_arch_cfgs = [[] for _ in range(n_hid+1)] # this is the list of configs that will be returned
        # check the list length
        if len(quant_cfg) == 1:
            quant_cfg = quant_cfg[0]
            # -- use the same config through the net
            assert isinstance(quant_cfg, dict)
            quant_cfg = remove_invalid_args(quant_cfg)
            # repeat quant_cfg n_hid+1 times, but set q_suppress = 0 in last element if the 'activation' flag is True
            quant_arch_cfgs = [quant_cfg.copy() for _ in  range(n_hid+1)]

        # check that elements in the list conform with the argument template, prune the non-conforming elements
        elif len(quant_cfg) == n_hid +1:
            # -- use each config
            for n, cfg_hid in enumerate(quant_cfg):
                assert isinstance(cfg_hid, dict)
                cfg_hid = remove_invalid_args(cfg_hid)
                quant_arch_cfgs[n] = cfg_hid.copy()

        else:
            # -- use the first config
            assert isinstance(quant_cfg[0], dict)
            quant_arch_cfgs = [quant_cfg[0].copy() for _ in  range(n_hid+1)]
            print("WARNING: the number of quantization configs is not corresponding to the number of hidden layers. Using the first config only")

        # the output config should never feature zero suppression for activation!
        # if activation and ('q_suppress' in quant_arch_cfgs[-1]):
        if 'q_suppress' in quant_arch_cfgs[-1]:
            if quant_arch_cfgs[-1]['q_suppress'] != 0.0:
                print('WARNING: q_suppress in last layer has to be ZERO, setting it in the quantization configuration extractor')
            quant_arch_cfgs[-1]['q_suppress'] = 0.0
        
        # return the configs
        return quant_arch_cfgs

    # process quant profiles as list
    def process_dict(quant_cfg, n_hid, activation):
        # config is a dict
        if isinstance(quant_cfg, dict):
            quant_cfg = remove_invalid_args(quant_cfg)
            # use this config all over the network
            quant_arch_cfgs = [quant_cfg.copy() for _ in  range(n_hid+1)]
        
        if isinstance(quant_cfg, list):
            quant_arch_cfgs = process_config_list(quant_cfg, n_hid, activation)
        return quant_arch_cfgs

    # ++ no quant profile
    if quant_cfg is None:
        return None
    
    # ++ quant_cfg is a list
    elif isinstance(quant_cfg, list):
        quant_arch_cfgs = process_config_list(quant_cfg, n_hid, activation)
        # return the configs
        return quant_arch_cfgs
    
    # ++ quant_cfg is a dict
    # assert that quant_arch and quant_acts have the right sizes
    elif isinstance(quant_cfg, dict):
        # it has 'pi' as key -- reminiescence from SB3's synthax
        if 'pi' in list(quant_cfg.keys()): quant_cfg = quant_cfg.get('pi', [])
        # config is a dict
        quant_arch_cfgs = process_dict(quant_cfg, n_hid, activation)

        # the output config should never feature zero suppression for activation!
        if activation and ('q_suppress' in quant_arch_cfgs[-1]):
            if quant_arch_cfgs[-1]['q_suppress'] != 0.0:
                print('WARNING: q_suppress in last layer has to be ZERO, setting it in the quantization configuration extractor')
            quant_arch_cfgs[-1]['q_suppress'] = 0.0

        # return the configs
        return quant_arch_cfgs


# a function to discrize values from a tensor (weights or activations), based on a template tensor
def discretize(contValue: torch.tensor, discValues: torch.tensor):
    discValues_ = discValues.expand( *contValue.shape, *discValues.shape )
    discValues_ = torch.permute( discValues_, (-1, *[i for i in range(len(contValue.shape))]) )
    diff    = discValues_ - contValue
    absDiff = torch.abs(diff)
    minIdx  = torch.argmin(absDiff, dim=0)
    return discValues[minIdx], minIdx


def add_noise( x, sd_noise ):
    '''
    Simple function that adds gaussian noise
    Used in this code-base to add noise to weights, so to simulate the stochasticity in Non-Volatile Memory
    For context, RRAMs and PCMs both have stochasticity in their conductance after 1-shot programming in the [10-20]% range.
    Such distribution can be considerably narrowed via read-and-verify programming schemes, brining the standard deviation down to [2-5]%. 
    '''
    scale = sd_noise*torch.max(torch.abs(x))
    return x + torch.randn_like(x) * scale


def quantize_static(x, levels=None, minmax=None):
    '''
    This function quantizes the x tensor
    Parameters:
        - x: tensor
        - levels: number of levels or 1D tensor of possible weight values
        - minmax: list or tuple of 2 values, overrides the quantiles and uses the given values to set scale_up and scale_dw
    '''
    if levels is None:
        # no quantization
        return x
    elif not isinstance(levels, int):
        raise TypeError("Quantization levels must be of type `int`")

    scale_dw = minmax[0]
    scale_up = minmax[1]

    # normalize x
    x = (x - scale_dw) / (scale_up - scale_dw)
    # round the tensor
    x = torch.clip(torch.round(x * (levels - 1), decimals=0), 0, (levels - 1))
    # return the float representation
    return (x / (levels - 1)) * (scale_up - scale_dw) + scale_dw

    
def quantize(x, levels=None, fake_quant=True, symmetric=True, cut=None):
    '''
    This function quantizes the x tensor
    Parameters:
        - x: tensor
        - levels: number of levels or 1D tensor of possible weight values
        - fake_quant: returns fp32 with same amplitude than x, otherwise it returns integers
        - symmetric: same quantization used for upper and lowe scaling factors
        - cut: list of 2 values, First used for lower scaling factor, Second used for upper scaling factor. In [0,1]
    '''
    if levels is None:
        # no quantization
        return x
    elif not isinstance(levels, int):
        raise TypeError("Quantization levels must be of type `int`")

    # find the scaling factors
    if symmetric:
        if cut is None:
            cut = 1.0
        if not isinstance(cut, float) \
                or cut < 0.0 \
                or cut > 1.0:
            raise ValueError("When `symmetric=True`, `cut` must be a float between 0.0 and 1.0")

        scale_up = torch.quantile(torch.abs(x), q=cut)
        scale_dw = -scale_up
    else:
        if cut is None:
            cut = (0.0, 1.0)
        if not isinstance(cut, tuple) \
                or not len(cut) == 2 \
                or cut[0] < 0.0 \
                or cut[0] > 1.0 \
                or cut[1] < 0.0 \
                or cut[1] > 1.0:
            raise ValueError("When `symmetric=False`, `cut` must be a tuple of two floats between 0.0 and 1.0, respectively")
        
        scale_up = torch.quantile(x, q=cut[1])
        scale_dw = torch.quantile(x, q=cut[0])
    # normalize x
    x = (x - scale_dw) / (scale_up - scale_dw)
    # round the tensor
    x = torch.clip(torch.round(x * (levels - 1), decimals=0), 0, (levels - 1))
    if fake_quant:
        # return the float representation
        return (x / (levels - 1)) * (scale_up - scale_dw) + scale_dw
    else:
        # return the int representation
        return x


# Discretizing, Adding noise, but maintaining the gradients with the STE techniques
# TODO: add a 'RRAM' noise profile
class QNSTE(torch.autograd.Function):
    """
    This function quantized the input tensor and adds noise on top of it.
    It takes three main arguments:
        - number of levels: keeping in mind that num of bits = log_2(levels)
        - level distribution: normalized between -1 and 1
        - noise_sd : as we apply gaussian noise, this is the standard deviation
    """
    @staticmethod
    def forward(ctx, x, levels=None, symmetric=True, cut=None, minmax=None, sd_noise=None):
        """
        In the forward pass we quantize and add noise
        """
        ctx.save_for_backward(x)
        ### quantize
        if levels is not None:
            if minmax is not None:
                x = quantize_static(x, levels=levels, minmax=minmax)
            else:
                x = quantize(x, levels=levels, fake_quant=True, symmetric=symmetric, cut=cut)
        ### add noise (from gaussian distr)
        if sd_noise is not None:
            x = add_noise(x, sd_noise)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        """
        In the backward pass we simply return the origina input tensor
        as in the Straight Through Estimator fashion.
        """
        return grad_output, None, None, None, None, None, None


# The Linear layer with quantized weights and biases
class LinearQuant(nn.Module):
    def __init__(self, in_features, out_features, bias=False,
                 levels=None, fake_quant=True, symmetric=True,
                 cut=None, enable_quant=True, minmax=None, sd_noise=None,
                 q_suppress=None):
        super().__init__()
        # self.weight = nn.Parameter(torch.randn((dim_out, dim_in)))
        # self.bias = nn.Parameter(torch.randn(dim_out)) if bias else None
        self.levels = levels
        self.fake_quant = fake_quant
        self.symmetric = symmetric
        self.cut = cut
        self.minmax = minmax
        self.sd_noise = sd_noise

        self.in_features = in_features
        self.out_features = out_features
        self.enable_quant = enable_quant
        self.q_suppress = q_suppress
        if isinstance(q_suppress, float):
            if q_suppress > 0 and q_suppress < 1:
                self.zero_suppression_fn = partial(zero_suppress, q=q_suppress)
            else: self.zero_suppression_fn = torch.nn.Identity()
        else: self.zero_suppression_fn = torch.nn.Identity()

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else: self.bias = None

        # Apply Kaiming initialization
        self.set_parameters()


    def set_parameters(self):
        # Kaiming initialization for weights
        # nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        k = math.sqrt(1/self.in_features)
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)

        # Initialize bias (optional, similar to PyTorch's Linear)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def get_quantized_weight(self):
        if self.enable_quant:
            return QNSTE.apply(
                self.zero_suppression_fn( self.weight ),
                self.levels,
                self.symmetric,
                self.cut,
                self.minmax,
                self.sd_noise,
                )
        else:
            return self.weight

    quantized_weight = property(get_quantized_weight, None)

    def get_quantized_bias(self):
        if self.enable_quant:
            return QNSTE.apply(
                self.zero_suppression_fn( self.bias ),
                self.levels,
                self.symmetric,
                self.cut,
                self.minmax,
                self.sd_noise,
                )
        else:
            return self.bias

    quantized_bias = property(get_quantized_bias, None)

    def forward(self, x):
        if self.bias is not None:
            return x @ self.quantized_weight.T + self.quantized_bias #w_q @ x + b_q
        else:
            return x @ self.quantized_weight.T #w_q @ x
        
    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, quant levels={self.levels}, cut={self.cut}, symmetric={self.symmetric}, sd_noise={self.sd_noise}, q_suppression={self.q_suppress}"
        

# A nn.Module that adds quantized biases
# NOT USED IN THE REPO - TODO: eliminate
class BiasQuant(nn.Module):
    def __init__(self, dim, dim_in=None,
                 levels=None, fake_quant=True, symmetric=False,
                 cut=None, enable_quant=True):
        super().__init__()
        # dim_in: the fan in of that layer

        self.levels = levels
        self.fake_quant = fake_quant
        self.symmetric = symmetric
        self.cut = cut

        self.dim_out = dim
        if dim_in is None: self.dim_in = dim
        else: self.dim_in = dim_in
        self.enable_quant = enable_quant

        self.bias = nn.Parameter(torch.empty(dim))

        # Apply Kaiming initialization
        self.set_parameters()

        
    def set_parameters(self):
        # Kaiming initialization for weights
        # nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        k = math.sqrt(1/self.dim_in)
        bound = 1 / math.sqrt(self.dim_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def get_quantized_bias(self):
        if self.enable_quant:
            return QNSTE.apply(
                self.bias,
                self.levels,
                self.symmetric,
                self.cut
                )
        else:
            return self.bias

    quantized_bias = property(get_quantized_bias, None)

    def forward(self):
        return self.quantized_bias
    
# A module that quantizes activations from a layer
class ActivationQuant( nn.Module ):
    def __init__( self,
                 levels=None, fake_quant=True, symmetric=True,
                 cut=None, enable_quant=True, minmax=None, sd_noise=None,
                 q_suppress=None):
        super().__init__()
        self.levels = levels
        self.symmetric = symmetric
        self.cut = cut
        self.enable_quant = enable_quant
        self.minmax = minmax
        self.sd_noise = sd_noise

        self.q_suppress = q_suppress
        if isinstance(q_suppress, float):
            if q_suppress > 0 and q_suppress < 1:
                self.zero_suppression_fn = partial(zero_suppress, q=q_suppress)
            else: self.zero_suppression_fn = torch.nn.Identity()
        else: self.zero_suppression_fn = torch.nn.Identity()

    def forward( self, x ):
        if self.enable_quant:
            # print(x.shape)
            # print( self.zero_suppression_fn( x ).shape )
            return QNSTE.apply(
                self.zero_suppression_fn( x ),
                # x,
                self.levels,
                self.symmetric,
                self.cut,
                self.minmax,
                self.sd_noise,
                )
        else:
            return x
