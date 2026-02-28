import os
import math
import torch
import numpy as np
import pandas as pd


# compute the non-zero activations per layer
def compute_gamma( monitor_collection ):
    Alayers = np.zeros( ( len(monitor_collection), len(monitor_collection['policy1']['states_net']) ) )
    for k, key in enumerate(monitor_collection):
        mon = monitor_collection[key]
        for s, subkey in enumerate( mon['states_net'] ):
            Alayers[k, s] = np.mean( monitor_collection[key]['states_net'][subkey][0] != 0. ) # mean over time and neurons
            # Alayers[k, s] = np.mean( monitor_collection[key]['states_net'][subkey][0] == 0. ) # mean over time and neurons
    return Alayers

# compute frequency encoder/decoder
def compute_encoder_decoder_freq( monitor_collection ):
    Freq_encoder = np.zeros( ( len(monitor_collection) ) )
    Freq_decoder = np.zeros( ( len(monitor_collection) ) )
    for k, key in enumerate(monitor_collection):
        Freq_encoder[k] = np.mean( monitor_collection[key]['spikes_encoder'] != 0. ) # mean over time and neurons
        Freq_decoder[k] = np.mean( monitor_collection[key]['spikes_decoder'] != 0. ) # mean over time and neurons
    return Freq_encoder.mean(), Freq_decoder.mean()

# compute activity of observations/actions
def compute_input_output_activity( monitor_collection ):
    Freq_encoder = np.zeros( ( len(monitor_collection) ) )
    Freq_decoder = np.zeros( ( len(monitor_collection) ) )
    for k, key in enumerate(monitor_collection):
        Freq_encoder[k] = np.mean( np.abs(monitor_collection[key]['observation']) != 0. )/3. # mean over time and neurons
        Freq_decoder[k] = np.mean( np.abs(monitor_collection[key]['actions']) != 0. ) # mean over time and neurons
    return Freq_encoder.mean(), Freq_decoder.mean()

E_45nm = { # dictionary of energy per operations
    'AC' : 0.13, # times MAC energy
    'MAC' : 1.,
    'Rweight' : 5.4,
    'Wweight' : 5.4,
    'Rreg' : 0.,
    'Wreg' : 0.
 }

E_65nm = { # dictionary of energy per operations
    'AC' : 0.06, # times MAC energy
    'MAC' : 1.,
    'Rweight' : 6.,
    'Wweight' : 6.,
    'Rreg' : 1.,
    'Wreg' : 1.
 }

def flatten_dict(d, parent_key="", sep="_"):
    """
    Flatten a nested dictionary by appending subkeys to parent keys.
    Example:
    {'a': {'x': 1, 'y': 2}} -> {'a_x': 1, 'a_y': 2}
    """
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items

### The following is inspired by https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9927729

def compute_relative_energy_mlp_layer( 
        E : dict, # dictionary with the energy for different operations
        Npre: int = 6, # num of pre-synaptic inputs
        Npost : int = 256, # num of neurons per 
        Spre    : float = 0.5, # ratio of active neurons PRE (non-zero outputs) 
        Spost : float = 0.5, # ratio of active neurons POST (non-zero outputs)
        t_steps : int = 1 # time steps, ignore here
        ):
    '''
    EANN = Nsyn x (ERiact + ERweight + ERpsum + EWpsum + EMAC )
    '''
    energy_layer = Npost * Npre * Spre * ( E['Rreg'] + E['Rweight'] +
                                   E['Rreg'] + E['Wreg'] + E['MAC'] )
    return energy_layer


def compute_relative_energy_rnn_layer( 
        E : dict, # dictionary with the energy for different operations
        Npre: int = 6, # num of pre-synaptic inputs
        Npost : int = 256, # num of neurons per 
        Spre    : float = 0.5, # ratio of active neurons PRE (non-zero outputs) 
        Spost : float = 0.5, # ratio of active neurons POST (non-zero outputs)
        t_steps : int = 1 # time steps, ignore here
        ):
    '''
    EANN = Nsyn x (ERiact + ERweight + ERpsum + EWpsum + EMAC
    '''
    energy_layer = Npost * Npre * Spre * ( E['Rreg'] + E['Rweight'] +
                                   E['Rreg'] + E['Wreg'] + E['MAC'] )
    energy_layer += Npost * Npost * Spost * ( E['Rreg'] + E['Rweight'] +
                                   E['Rreg'] + E['Wreg'] + E['MAC'] )
    return energy_layer


def compute_relative_energy_lif_layer( 
        E : dict, # dictionary with the energy for different operations
        Npre: int = 6, # num of pre-synaptic inputs
        Npost : int = 256, # num of neurons per 
        Spre    : float = 0.5, # ratio of active neurons PRE (non-zero outputs) 
        Spost : float = 0.5, # ratio of active neurons POST (non-zero outputs)
        t_steps : int = 5 # time steps, ignore here
        ):
    
    '''
    Elif = Nsyn x Nspikes/syn x (ERweight + ERstate + EWstate + EAC ) + Nneur x T x (ERstate+EWstate + EMAC
    '''
    energy_layer = Npost * Npre * Spre * ( E['Rreg'] + E['Rweight'] + 
                                          E['Wreg'] + E['AC'] ) + \
                                   Npost * t_steps * ( 
                                        E['MAC'] + E['Rreg'] + E['Wreg']
                                            )
    return energy_layer


def compute_relative_energy_rlif_layer( 
        E : dict, # dictionary with the energy for different operations
        Npre: int = 6, # num of pre-synaptic inputs
        Npost : int = 256, # num of neurons per 
        Spre    : float = 0.5, # ratio of active neurons PRE (non-zero outputs) 
        Spost : float = 0.5, # ratio of active neurons POST (non-zero outputs)
        t_steps : int = 5 # time steps, ignore here
        ):
    
    '''
    Elif = Nsyn x Nspikes/syn x (ERweight + ERstate + EWstate + EAC) + Nneur x T x (ERstate+EWstate + EMAC) )
    '''
    energy_layer = Npost * Npre * Spre * ( E['Rweight'] + E['Rweight'] + 
                                          E['Wreg'] + E['AC'] ) + \
                                   Npost * t_steps * ( 
                                       E['Rreg'] + E['Wreg'] + E['MAC']
                                            )
    energy_rec   = Npost * Npre * Spost * (E['Rweight'] + E['Rweight'] + 
                                          E['Wreg'] + E['AC'])
    return energy_layer + energy_rec


__dict_compute_layer__ = {
    'snn' : compute_relative_energy_lif_layer,
    'mosaic' : compute_relative_energy_rlif_layer,
    'mlp' : compute_relative_energy_mlp_layer,
    'rnn' : compute_relative_energy_rnn_layer
}

__dict_compute_last_layer__ = {
    'snn' : compute_relative_energy_lif_layer,
    'mosaic' : compute_relative_energy_lif_layer,
    'mlp' : compute_relative_energy_mlp_layer,
    'rnn' : compute_relative_energy_mlp_layer
}


def compute_inference_energy( monitor_collection, 
                              net_arch = [6, 256, 17], 
                              t_step = 1, 
                              model_type = 'mlp',
                              log_dir = './logs'
                              ):

    # define the function to compute the layer energy
    assert model_type in __dict_compute_layer__.keys(), f"ERROR: {model_type} not in {__dict_compute_layer__.keys()}"
    compute_E_layer = __dict_compute_layer__[model_type]
    compute_E_last_layer = __dict_compute_last_layer__[model_type]

    # compute gamma factor (sparsity)
    Alayers = compute_gamma( monitor_collection=monitor_collection )
    
    # compute energies per layer
    E_layers = np.zeros( (len(net_arch)-1, 2) ) # 2 is because 
    for l in range( len(net_arch)-1 ):
        Npre    = net_arch[l]
        Npost   = net_arch[l+1]
        Spre    = Alayers.mean(0)[l]
        Spost   = Alayers.mean(0)[l+1]
        if l != len(net_arch) - 2 :
            E_layers[l, 0] = compute_E_layer( E_45nm, Npre, Npost, Spre, Spost, t_step )
            E_layers[l, 1] = compute_E_layer( E_65nm, Npre, Npost, Spre, Spost, t_step )
        else: 
            E_layers[l, 0] = compute_E_last_layer( E_45nm, Npre, Npost, Spre, Spost, t_step )
            E_layers[l, 1] = compute_E_last_layer( E_65nm, Npre, Npost, Spre, Spost, t_step )

    # Save energy per layer to CSV
    os.makedirs(log_dir, exist_ok=True)
    df_energy = pd.DataFrame(
        E_layers,
        columns=["distill_monitors/Energy_45nm(pJ)", "distill_monitors/Energy_65nm(pJ)"],
        index=[f"Layer_{i}" for i in range(len(E_layers))]
    )
    df_energy.to_csv(os.path.join(log_dir, "inference_energy.csv"))

    df_sparsity = pd.DataFrame(
        1- Alayers.mean(0), # NOTE: A is activity which is 1-sparsity
        columns=["distill_monitors/Sparsity"],
        index=[f"Layer_{i}" for i in range(len(Alayers.mean(0)))]
    )
    df_sparsity.to_csv(os.path.join(log_dir, "inference_sparsity.csv"))

    # compute stats for Encoding and Decoding if model_type is in ['snn', 'mosaic']
    if model_type in ['snn', 'mosaic']:
        S_encoder, S_decoder = compute_encoder_decoder_freq(monitor_collection)
        A_obs, A_actions = compute_input_output_activity(monitor_collection)
    else: 
        S_encoder, S_decoder = math.nan, math.nan
        A_obs, A_actions = math.nan, math.nan

    # Save encoder/decoder activity
    df_encoding = pd.DataFrame({
        "distill_monitors/Encoder_rate": [S_encoder],
        "distill_monitors/Decoder_rate": [S_decoder]
    })
    df_encoding.to_csv(os.path.join(log_dir, "encoding_decoding_activity.csv"), index=False)

    # Save input/output activity
    df_io = pd.DataFrame({
        "distill_monitors/Input_activity": [A_obs],
        "distill_monitors/Output_activity": [A_actions]
    })
    df_io.to_csv(os.path.join(log_dir, "input_output_activity.csv"), index=False)

    # return all the generated data
    monitor_dict = {}
    for d in [ flatten_dict( df_energy.to_dict() ),  
               flatten_dict( df_sparsity.to_dict() ), 
               flatten_dict( df_encoding.to_dict() ), 
               flatten_dict( df_io.to_dict() ), 
               flatten_dict( df_encoding.to_dict() ) ]:
        monitor_dict.update(d)
    return monitor_dict
    
