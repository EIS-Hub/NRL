import os
import yaml
import torch
import argparse
import numpy as np
from functools import partial
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, random_split


def recursive_update(d, u):
    """Recursively update dict `d` with values from `u`."""
    for k, v in u.items():
        if isinstance(v, dict) and k in d and isinstance(d[k], dict):
            recursive_update(d[k], v)
        else:
            d[k] = v
    return d

def load_config( cfg_path='./configs/student', cfg_name = 'base_cfg.yaml' ):
    config_path = os.path.join( cfg_path, cfg_name )
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg


########################################
### ===   The Teacher's Dataset  === ###
########################################

class RolloutDataset(Dataset):
    def __init__(self, npz_file, device = 'cpu', dtype=torch.float32,
                 recurrent_agent=False, sequence_length=64):
        """
        Args:
            npz_file (str): Path to stored rollout data.
            recurrent_agent (bool): If True, prepares sequential data for RNNs.
            sequence_length (int): Length of input sequences for RNNs.
        """
        # Load rollout data
        data = np.load(npz_file, mmap_mode='r')

        # Convert numpy arrays to PyTorch tensors
        self.observations = torch.tensor(data["obs"], dtype=dtype)
        self.actions = torch.tensor(data["actions"], dtype=dtype)
        self.rewards = torch.tensor(data["rewards"], dtype=dtype)
        self.next_observations = torch.tensor(data["next_obs"], dtype=dtype)
        self.dones = torch.tensor(data["dones"], dtype=dtype)  # Booleans (0 or 1)
        if "log_std" in data.keys():
            self.log_std = torch.tensor(data["log_std"], dtype=dtype) 
        else: self.log_std = None
        if "mean_actions" in data.keys():
            self.mean_actions = torch.tensor(data["mean_actions"], dtype=dtype) 
        else: self.mean_actions = None

        # Store parameters
        self.recurrent_agent = recurrent_agent
        self.sequence_length = sequence_length

    def __len__(self):
        if self.recurrent_agent:
            return len(self.observations) - self.sequence_length  # Enough for sequences
        return len(self.observations)  # Regular samples

    def __getitem__(self, idx):
        if self.recurrent_agent:
            # Return a sequence of observations, actions, and hidden state tracking
            obs_seq = self.observations[idx : idx + self.sequence_length]
            action_seq = self.actions[idx : idx + self.sequence_length]
            reward_seq = self.rewards[idx : idx + self.sequence_length]
            next_obs_seq = self.next_observations[idx : idx + self.sequence_length]
            done_seq = self.dones[idx : idx + self.sequence_length]

            dict_out = {
                "obs": obs_seq,  # Shape: (seq_len, obs_dim)
                "action": action_seq,  # Shape: (seq_len, action_dim)
                "reward": reward_seq,  # Shape: (seq_len,)
                "next_obs": next_obs_seq,  # Shape: (seq_len, obs_dim)
                "done": done_seq,  # Shape: (seq_len,)
                # "log_std" : log_std_seq
            }

            if self.log_std is not None:
                dict_out['log_std'] = self.log_std[idx: idx + self.sequence_length]
            # else: log_std_seq = None
            if self.mean_actions is not None:
                dict_out['mean_action'] = self.mean_actions[idx: idx + self.sequence_length]

            return dict_out
        
        else:

            dict_out =  {
                "obs": self.observations[idx],
                "action": self.actions[idx],
                "reward": self.rewards[idx],
                "next_obs": self.next_observations[idx],
                "done": self.dones[idx],
                # "log_std": log_std
            }

            if self.log_std is not None:
                dict_out['log_std'] = self.log_std[idx]
            if self.mean_actions is not None:
                dict_out['mean_action'] = self.mean_actions[idx]
            # else: log_std = None
            # Standard dataset (single transitions)
            return dict_out
        
def fast_collate_fn_old(batch, recurrent: bool = False): # TODO: delete, not used anymore...
    """
    Fast collate function that stacks dicts of tensors without moving to GPU.
    DataLoader with pin_memory=True handles fast transfer to GPU later.
    """
    if isinstance(batch[0], dict):
        batch_out = {}
        for key in batch[0].keys():
            batch_out[key] = torch.stack([sample[key] for sample in batch])
            if recurrent and (len(batch_out[key].shape) > 2 or (key == 'done') ):
                batch_out[key] = batch_out[key].swapaxes(0,1)
        return batch_out
    else:
        return torch.stack(batch).swapaxes(0,1)
    

def fast_collate_fn(
    batch,
    *,
    recurrent: bool = False,           # switch behaviour here
    extra_transpose_keys=('done',),    # keys you always want transposed when recurrent
):
    """
    Fast collation that stacks dicts of tensors.

    Parameters
    ----------
    batch : list
        A list coming directly from the Dataset’s __getitem__.
    recurrent : bool, default False
        If True, also transpose keys in *extra_transpose_keys* in addition
        to tensors with >2 dims.
    extra_transpose_keys : tuple[str]
        Keys that need a time-major layout (T,B, …) when *recurrent=True*.

    Returns
    -------
    dict[str, Tensor] | Tensor
    """
    # ——— dict-style samples ————————————————————————————————
    if isinstance(batch[0], dict):
        out = {}
        for k in batch[0]:
            stacked = torch.stack([b[k] for b in batch])        # (B, …)

            need_transpose = stacked.ndim > 2
            if recurrent and k in extra_transpose_keys:
                need_transpose = True

            if need_transpose:
                stacked = stacked.movedim(0, 1)                # (T, B, …)

            out[k] = stacked
        return out

    # ——— tensor-style samples ————————————————————————————————
    stacked = torch.stack(batch)                                # (B, …)
    return stacked.movedim(0, 1)                                # (T, B, …)


# Load the dataset from the teacher
def load_teacher_dataset(batch_size, 
                         sequence_length, 
                         path_teacher,
                         reward_threshold : int = None, 
                         recurrent_agent:bool = True, 
                         num_workers :int = 4):

    # Load dataset & create DataLoader
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        
    g = torch.Generator()
    g.manual_seed(0)
    addon_rew_thr = '' if reward_threshold is None else f"_R{int(reward_threshold)}"
    path_dataset = path_teacher + f'/dataset{addon_rew_thr}.npz'
    dataset = RolloutDataset(path_dataset, 
                             sequence_length=sequence_length, 
                             recurrent_agent=recurrent_agent,
                            )

    dataloader = DataLoader(dataset, 
                            batch_size=batch_size, 
                            shuffle=True,
                            pin_memory=True, 
                            num_workers=num_workers,
                            # worker_init_fn=seed_worker,
                            generator=g,
                            collate_fn=partial(fast_collate_fn, recurrent=recurrent_agent)
                            )
    return dataloader


def save_state_compressed( recorded_state, data_folder ):

    assert len( recorded_state ) >4, "ERROR: When saving the recorded state, 'recorded_states' does not have enough entries"
    # looping over time, recovering the whole history
    spikes_in    = np.array( [ state[0] for state in recorded_state ], dtype=np.uint8 ) #fp32 array
    spikes_out   = np.array( [ state[1] for state in recorded_state ], dtype=np.uint8 )
    states_snn   = [ state[2] for state in recorded_state ]
    features     = np.array( [ state[3] for state in recorded_state ], dtype=np.float16 )
    actions      = np.array( [ state[4] for state in recorded_state ] , dtype=np.float16)

    # convert spikes_in to binary
    spikes_in_bin   = np.packbits(spikes_in, axis=-1) # uint8
    spikes_out_bin  = np.packbits(spikes_out, axis=-1)

    # convert states to arrays
    num_layers = len( states_snn[0][0] )
    time_steps = len( states_snn[0] )
    tot_steps  = len( states_snn )
    layer_sizes = np.array( [ state.shape[-1] for state in states_snn[0][0] ] )
    # print( f"num_layer {num_layers}, time_steps {time_steps}, tot_steps {tot_steps}, layer_sizes {layer_sizes}" )
    # flatten the states over all layers
    states_snn_flat = np.zeros( (tot_steps, time_steps, sum(layer_sizes) ) )
    for step in range( tot_steps ):
        for t in range( time_steps ):
            for l, lay_size in enumerate( layer_sizes ):
                states_snn_flat[step, t] = np.hstack( states_snn[step][t] )

    # check that the directory exists
    os.makedirs(data_folder,exist_ok=True)
    # save in .npz format
    np.savez_compressed( data_folder + '/recorded_states.npz',
        # input spikes
        spikes_in_bin = spikes_in_bin,
        spikes_in_shape = spikes_in.shape,

        # output spikes
        spikes_out_bin = spikes_out_bin,
        spikes_out_shape = spikes_out.shape,

        # the other states are not compressed
        features = features,
        actions = actions,

        # the flattened states
        num_layers = num_layers,
        time_steps = time_steps,
        tot_steps = tot_steps,
        layer_sizes = layer_sizes,
        states_snn_flat = states_snn_flat.astype(np.float16),
    )

