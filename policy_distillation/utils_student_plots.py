# attach parent directory
import yaml
import torch
import sys, os
import numpy as np
from functools import partial
import matplotlib.pyplot as plt
from utils.utils_evaluate import evaluate_policy_masked

# POLICY MONITOR COLLECTION FOR DEBUGGING
def collect_monitors(self):
    '''
    A function that collect monitors from the actor to quantify:
        - sparsity in each layers
        - energy spent at each layer
        - encoder/decoder stats is the actor is Spiking/Event-based
    '''
    [reward_mean, reward_std], [mean_l, std_l], monitor_collection = evaluate_policy_masked(self.model, env=self.env, 
                                                        rram_noise=self.cfg.get('rram_noise', False),
                                                        return_agent_monitor=True)
    # saving the original monitor
    self.logger.log_monitors( data=monitor_collection )

    # performing analysis on the monitors
    from models.utils_energy_estimation import compute_inference_energy
    if self.cfg['student_type'] in ['snn', 'mosaic']:
        net_arch = [self.in_size*self.model.pop_size] + self.model.net_arch['pi'] + [self.out_size*self.model.pop_out]
    elif self.cfg['student_type'] == 'rnn':
        net_arch = [self.in_size] + [self.model.hidden_size]*self.model.num_layers + [self.out_size]
    else: net_arch = [self.in_size] + self.model.net_arch['pi'] + [self.out_size]
    monitors_dict = compute_inference_energy(
        monitor_collection,
        net_arch = net_arch,
        t_step = 1 if self.cfg['student_type'] not in ['snn', 'mosaic'] else self.model.steps,
        model_type = self.cfg['student_type'],
        log_dir = self.path_checkpoints
    )

    # return the actions for plotting
    actions_plot = []
    for k in monitor_collection.keys():
        actions_plot.append( monitor_collection[k]['actions'] )

    return [reward_mean, reward_std], [mean_l, std_l], monitors_dict, actions_plot, monitor_collection

# PLOTS FOR DEBUGGING - STUDENT-ACTIONS VS TARGET-ACTIONS
def plot_actions_vs_targets(actions: torch.Tensor, target_actions: torch.Tensor, batch_idx: int = 0):
    """
    Plot actions vs target_actions for one batch.
    
    Args:
        actions (torch.Tensor): shape [T, B, O]
        target_actions (torch.Tensor): shape [T, B, O]
        batch_idx (int): which batch to visualize (default: 0)
    """
    assert actions.shape == target_actions.shape, "actions and target_actions must have same shape"
    T, B, O = actions.shape
    
    # Select one batch
    actions_b = actions[:, batch_idx, :].detach().cpu().numpy()
    targets_b = target_actions[:, batch_idx, :].detach().cpu().numpy()
    
    time = range(T)
    colors = plt.cm.tab10.colors  # up to 10 unique colors, then repeats
    
    fig, ax = plt.subplots(figsize=(6, 4))
    for o in range(O):
        color = colors[o % len(colors)]
        ax.plot(time, actions_b[:, o], label=f"action dim {o}", color=color)
        ax.plot(time, targets_b[:, o], linestyle="--", color=color, alpha=0.8, label=f"target dim {o}")
    
    ax.set_xlabel("Time step")
    ax.set_ylabel("Value")
    ax.set_title(f"Actions vs Target Actions (batch {batch_idx})")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    # plt.show()
    return fig


# PLOTS FOR DEBUGGING - ACTION ROLLOUT
def plot_actions_rollouts( actions: torch.Tensor ):
    """
    Plot actions during the rollojt.
    
    Args:
        actions (torch.Tensor): shape [T, B, O]
    """
    if len(actions.shape) == 2:
        T, O = actions.shape
        actions = actions.unsqueeze(1)
    else:
        T, B, O = actions.shape
    
    time = range(T)
    colors = plt.cm.tab10.colors  # up to 10 unique colors, then repeats
    
    fig, ax = plt.subplots(figsize=(6, 4))
    for o in range(O):
        color = colors[o % len(colors)]
        ax.plot(time, actions[:,:, o], label=f"action dim {o}", color=color)
    
    ax.set_xlabel("Time step")
    ax.set_ylabel("Value")
    ax.set_title(f"Actions during rollout")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    # plt.show()
    return fig


def plot_hidden_activations_rollout(
    monitor_collection: dict,
    episode_key: str = None,
    batch_idx: int = 0,
    include_input: bool = False,
    include_output: bool = False,
    max_neurons: int = 8,
    heatmap: bool = False,
    firing_rate: bool = False,
    normalize_firing_rate: bool = False,
):
    """
    Plot hidden-layer activations over time from a rollout monitor.

    Args:
        monitor_collection (dict): output from evaluate_policy_masked / collect_monitors.
        episode_key (str): which episode to plot (default: first key).
        batch_idx (int): which batch index to visualize (default: 0).
        include_input (bool): include input layer (lay0) if present.
        include_output (bool): include output layer if present.
        max_neurons (int): plot up to this many neurons per layer.
        heatmap (bool): plot heatmap for all neurons (white=min, black=max).
        firing_rate (bool): for SNNs, sum spikes over internal steps before plotting.
        normalize_firing_rate (bool): divide summed spikes by number of steps.
    """
    if "states_net" in monitor_collection:
        episode_data = monitor_collection
    else:
        if episode_key is None:
            episode_key = sorted(monitor_collection.keys())[0]
        episode_data = monitor_collection[episode_key]

    states_net = episode_data.get("states_net", {})
    if not states_net:
        raise ValueError("states_net is empty; make sure record_states=True during rollout.")

    def _layer_index(k: str) -> int:
        try:
            return int(k.replace("lay", ""))
        except ValueError:
            return 1_000_000

    layer_keys = sorted(states_net.keys(), key=_layer_index)
    if not include_input and layer_keys:
        layer_keys = layer_keys[1:]
    if not include_output and layer_keys:
        layer_keys = layer_keys[:-1]

    figs = {}
    for key in layer_keys:
        arr = states_net[key]
        arr = np.array(arr)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr.squeeze(1)
        elif arr.ndim == 4:
            if firing_rate:
                # (rollout_T, steps, B, H) -> (rollout_T, B, H)
                steps = arr.shape[1]
                arr = arr.sum(axis=1)
                if normalize_firing_rate:
                    arr = arr / max(1, steps)
            else:
                firing_rate = True
                steps = arr.shape[1]
                arr = arr.sum(axis=1)
        if arr.ndim == 3:
            # (T, B, H)
            x = arr[:, batch_idx, :]
        elif arr.ndim == 2:
            # (T, H)
            x = arr
        else:
            raise ValueError(f"Unexpected shape for {key}: {arr.shape}")

        fig, ax = plt.subplots(figsize=(6, 4))
        if heatmap:
            # x: (T, H) -> show neurons on y-axis, time on x-axis
            im = ax.imshow(
                x.T,
                aspect="auto",
                origin="lower",
                cmap="gray_r",
                vmin=np.min(x),
                vmax=np.max(x),
            )
            ax.set_xlabel("Time step")
            ax.set_ylabel("Neuron")
            ax.set_title(f"Hidden activations heatmap - {key}")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            T, H = x.shape
            n_plot = min(H, max_neurons)
            time = range(T)
            colors = plt.cm.tab10.colors
            for i in range(n_plot):
                color = colors[i % len(colors)]
                ax.plot(time, x[:, i], color=color, alpha=0.9, label=f"unit {i}")

            ax.set_xlabel("Time step")
            ax.set_ylabel("Activation")
            ax.set_title(f"Hidden activations - {key}")
            ax.legend(loc="upper right", fontsize=8, ncol=2)
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        figs[key] = fig

    return figs
