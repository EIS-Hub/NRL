# attach parent directory
import sys, os
path = os.getcwd()

import yaml
import torch
from utils.utils_environment import load_env, sync_vec_normalize

# helper function to retrieve values from a dictionary or parsed_arguments, given a
def retrieve_value( args, hp_dict, key, default, priority_dict=True, verbose=False ): # TODO: assign priority to args or hp_dict
    # look for the key
    if (key not in hp_dict.keys()) and not ( hasattr( args, key ) ):
        if verbose: print('WARNING: key {key} not specified from arguments nor config file.')
        value = default
    elif key in hp_dict.keys():
        value = hp_dict[key]
    elif hasattr( args, key ):
        value = getattr( args, key )
    else: value = default
    return value


# Load the environment from the teacher
def load_env_from_teacher(args, hp_dict, env=None, reward_threshold:int=None):

    env_id              = hp_dict['env_id']
    dir_teacher         = hp_dict.get('path_teacher', 'logs_teacher')
    rl_algo_teacher     = hp_dict.get('rl_algo_teacher', 'sac')
    seed_teacher        = hp_dict.get('seed_teacher', 0)
    path_teacher        = f'{dir_teacher}/{env_id}/teacher/{rl_algo_teacher}_seed{seed_teacher}'

    # check if path_teacher exists
    assert os.path.exists( path_teacher ), f'ERROR: the selected teacher path {path_teacher} does not exist!'

    # the path of the environment
    addon_rew_thr = '' if reward_threshold is None else f"_R{int(reward_threshold)}"
    path_vec_normalize = path_teacher + f"/vec_normalize{addon_rew_thr}.pkl"

    # # transfer the environment from teacher to student
    # if env is None:
    #     file_name = f'./configs/teacher/{env_id}.yaml'
    #     with open( file_name ) as f:
    #         hp_dict_teacher = yaml.safe_load( f )
    #     env = load_env( env_id=env_id, training=False, **hp_dict_teacher['env_params'],
    #                         path_load = path_vec_normalize, render_mode=None, seed=seed_teacher )
        
    # else:
    #     env = VecNormalize.load( path_vec_normalize, env )

    file_name = f'./configs/teacher/{env_id}.yaml'
    with open( file_name ) as f:
        hp_dict_teacher = yaml.safe_load( f )
    env_teacher = load_env( env_id=env_id, training=False, **hp_dict_teacher['env_params'],
                    path_load = path_vec_normalize, render_mode=None, seed=seed_teacher )
    if env is not None:
        # synch the env with the teacher environment
        sync_vec_normalize( env, env_teacher )
    else: env = env_teacher

    # setting the environment 'training' to False
    env.training = False
    return env, path_teacher


# Load the student's HP
def load_student_HPs(args, hp_dict = None, config_name = None):

    # load hp_dict
    file_name = f'./configs/student/{args.env_id}/{config_name}.yaml'  #TODO: config_name not used for now. remove if not useful at all
    if hp_dict is None and (config_name is not None) and os.path.exists( file_name ):
        with open( file_name ) as f:
            hp_dict = yaml.safe_load( f )
    if hp_dict is None or ( not isinstance(hp_dict, dict)):
        file_name = f'./configs/student/{args.env_id}/{args.env_id}_{args.student_type}.yaml'
        assert os.path.exists( file_name ), f"ERROR: config path {file_name} does not exists"
        with open( file_name ) as f:
            hp_dict = yaml.safe_load( f )

    # preprocess hyperparams
    for kwargs_key in {"policy_kwargs", "replay_buffer_class", "replay_buffer_kwargs"}:
        if kwargs_key in hp_dict['network_params'].keys():
            if isinstance(hp_dict['network_params'][kwargs_key], str):
                hp_dict['network_params'][kwargs_key] = eval(hp_dict['network_params'][kwargs_key])
            else:
                assert isinstance(hp_dict['network_params'][kwargs_key], dict), f"{kwargs_key} is not a dictionary"
    return hp_dict


# LOSS FUNCTION
def composite_student_loss(
    student_actions,       # [T, B, O] or [B, O]
    teacher_actions,       # [T, B, O] or [B, O]
    student_logstd=None, 
    teacher_logstd=None,
    lambda_kl = 0.01,
    lambda_diff=0.,
    lambda_smooth=0.
):
    """
    Computes combined imitation + differential + smoothness loss,
    with optional gating of diff/smooth when their lambda is zero.
    """
    # Always compute MSE fit
    loss_mse = torch.nn.functional.mse_loss(student_actions, teacher_actions)
    total_loss = loss_mse
    
    # KL loss term
    lambda_kl = torch.clamp( torch.tensor(lambda_kl), 0, 1 ).item()
    assert lambda_kl <= 1.0, "ERROR: lambda_kl is not in [0,1]"
    loss_kl_val = 0.0
    if (student_logstd is not None) and (teacher_logstd is not None) and lambda_kl != 0:
        # variances
        var_t = torch.exp(2 * teacher_logstd)
        var_s = torch.exp(2 * student_logstd)

        # numerical safety (optional but helpful)
        eps = 1e-8
        var_s = torch.clamp(var_s, min=eps)
        var_t = torch.clamp(var_t, min=eps)

        # KL[teacher || student] for diagonal Gaussians
        kl_terms = (
            (student_logstd - teacher_logstd)                                   # log σ_S - log σ_T
            + (var_t + (teacher_actions - student_actions).pow(2)) / (2.0 * var_s)  # (σ_T^2 + Δμ^2)/(2 σ_S^2)
            - 0.5
        )
        loss_kl = kl_terms.mean(dim=-1).mean() # it was .sum first
        loss_kl_val = float(loss_kl.detach())

        total_loss =  total_loss * (1-lambda_kl) + lambda_kl * loss_kl
    
    loss_diff_val = 0.0
    loss_smooth_val = 0.0
    # Temporal difference fit
    if lambda_diff != 0:
        teacher_deltas = teacher_actions[1:] - teacher_actions[:-1]
        student_deltas = student_actions[1:] - student_actions[:-1]
        loss_diff = torch.nn.functional.mse_loss(student_deltas, teacher_deltas)
        total_loss = total_loss + lambda_diff * loss_diff
        loss_diff_val = loss_diff.item()

    # Smoothness fit
    if lambda_smooth != 0:
        student_deltas = student_actions[1:] - student_actions[:-1]  # safe to recompute
        loss_smooth = student_deltas.pow(2).mean()
        total_loss = total_loss + lambda_smooth * loss_smooth
        loss_smooth_val = loss_smooth.item()

    return total_loss, {
        "loss_mse": loss_mse.item(),
        "loss_kl": loss_kl_val,
        "loss_diff": loss_diff_val,
        "loss_smooth": loss_smooth_val
    }


# LEARNING RATE SCHEDULER
def config_lr_scheduler( optimizer, epochs, hp_dict, verbose=False ):
    # Setup learning rate scheduler based on hp_dict
    lr_schedule_cfg = hp_dict.get('lr_schedule', {})
    schedule_type = lr_schedule_cfg.get('type', 'constant')

    if schedule_type == 'cosine':
        min_lr = lr_schedule_cfg.get('min_lr', 1.e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr)
        if verbose: print(f"Using CosineAnnealingLR with min_lr={min_lr}")

    elif schedule_type == 'linear':
        min_lr = lr_schedule_cfg.get('min_lr', 1.e-4)
        # PyTorch doesn't have a direct LinearDecay, so we use LambdaLR
        def linear_lambda(epoch):
            return 1 - epoch / epochs * (1 - min_lr / hp_dict.get('lr', 1.0e-3))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=linear_lambda)
        if verbose: print(f"Using LinearDecayLR to min_lr={min_lr}")

    else:
        scheduler = None
        if verbose: print("Using constant learning rate.")
    
    return scheduler

# UPDATE LEARNING RATE SCHEDULER
def update_lr_scheduler(self):
    '''
    Update the Learning Rate scheduler
    '''
    # update LR scheduler
    if self.scheduler is not None:
        self.scheduler.step()
        if self.cfg.get('verbose', False):
            current_lr = self.scheduler.get_last_lr()[0]
            print(f"Learning rate adjusted to {current_lr:.6f}")
