import os
import yaml
import torch
import random
import numpy as np


# Setting the seed
def set_seed( seed ):
    # Set seed for PyTorch
    torch.manual_seed(seed)
    # Set seed for CUDA (if using GPUs)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
    # Ensure deterministic behavior for PyTorch operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set seed for NumPy
    np.random.seed(seed)
    # set a seed for 'random' in python
    random.seed(seed)

# Setting the GPU
def select_device( args, hp_dict, verbose=True ):

    # pririty to hp_dict (config file)
    if 'gpu_id' in hp_dict.keys():
        device_num = hp_dict['gpu_id']
    # and then from args
    elif hasattr(args, 'gpu_id'):
        device_num = args.gpu_id
    # default to cpu, if not set before
    else: device_num = 'cpu'

    if isinstance(device_num, int) and (device_num>=0):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device_num)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else: device = 'cpu'

    # enable faster fp32 matmul
    if device != 'cpu':
        # for speedup on the GPU
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
        torch.set_num_threads(1)  # avoid CPU thread thrash if envs use CPU too
        

    if verbose: print(f'Working on device {device}')
    return device

# Config utils
def load_config( cfg_path='./configs/student', cfg_name = 'base_cfg.yaml' ):
    config_path = os.path.join( cfg_path, cfg_name )
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg

def merge_dicts(x, y):
    z = x.copy()   # start with keys and values of x
    z.update(y)    # modifies z with keys and values of y
    return z

def transfer_args_to_subconfigs(base, teacher, student, finetuning ):
    key_transfer_list = ['seed', 'env_id', 'student_type']

    for key in key_transfer_list:
        teacher[key] = base[key]
        student[key] = base[key]
        finetuning[key] = base[key]

    # Shared spike-regularization knobs across distillation and finetuning.
    # Distillation reads these at top-level student config; SAC finetuning reads them under sac_params.
    if 'lambda_freq' in base:
        student['lambda_freq'] = base['lambda_freq']
        finetuning.setdefault('sac_params', {})['lambda_freq'] = base['lambda_freq']
    if 'mean_freq' in base:
        student['mean_freq'] = base['mean_freq']
        finetuning.setdefault('sac_params', {})['mean_freq'] = base['mean_freq']
    if 'make_video' in base:
        student['make_video'] = base['make_video']

    return base, teacher, student, finetuning


# load curriculum config: teacher + student + finetune
def load_global_config( args ):

    def remove_unselected_rl_algo_args(cfg):
        list_rl_algos_remove = ['sac', 'ppo', 'td3']
        # get the selected rl_algo (could be )
        rl_algo = cfg.get('rl_algo', 'sac')

        # if rl_algo + '_params' in cfg.keys():
        #     cfg = merge_dicts( cfg, cfg[ rl_algo + '_params' ] )
        # if 'network_params' not in cfg.keys(): # the default config for all rl_algos
        #     if rl_algo + '_network_params' in cfg.keys(): # rl_algo-specific config
        #         cfg['network_params'] = cfg[ rl_algo + '_network_params' ]
        
        if rl_algo in list_rl_algos_remove: list_rl_algos_remove.remove(rl_algo)
        # loop over these rl_algos and remove params and net_params
        for rl in list_rl_algos_remove:
            if rl + '_params' in cfg.keys(): cfg.pop(rl + '_params')
            if rl + '_network_params' in cfg.keys(): cfg.pop(rl+'_network_params')
        return cfg
    
    def synch_seed_teacher( cfg_base, list_actions ):
        for a, action in enumerate(list_actions):
            action_dict = cfg_base['curriculum'][a][action] # for the finetuning_learn action
            if 'seed_teacher' in action_dict: 
                cfg_base['curriculum'][a][action]['seed_teacher'] = cfg_base['seed']
            if 'cfg_teacher' in action_dict: # for the student_learn action
                if 'seed_teacher' in action_dict['cfg_teacher']:
                    cfg_base['curriculum'][a][action]['cfg_teacher']['seed_teacher'] = cfg_base['seed']

    # base config, the curriculum one
    cfg_base        = load_config( cfg_path=f'configs/', cfg_name=f'base_config.yaml' )
    cfg_base        = merge_dicts( cfg_base, args )
    list_actions = [k for elem in cfg_base["curriculum"] for k in elem]
    if cfg_base.get('synch_seed_teacher', False): synch_seed_teacher(cfg_base, list_actions)
        
    # load teacher config
    if "teacher_learn" in list_actions:
        cfg_teacher     = load_config( cfg_path=f'configs/teacher', cfg_name=f'{cfg_base["env_id"]}.yaml' )
        cfg_teacher     = remove_unselected_rl_algo_args(cfg_teacher)
    else: cfg_teacher = {}
    # load student config
    cfg_student     = load_config( cfg_path=f'configs/student/{cfg_base["env_id"]}', cfg_name=f'{cfg_base["env_id"]}_{cfg_base["student_type"]}.yaml' )
    # load finetune config
    if "student_finetune" in list_actions:
        cfg_finetuning  = load_config( cfg_path=f'configs/finetuning/{cfg_base["env_id"]}', cfg_name=f'{cfg_base["env_id"]}_{cfg_base["student_type"]}.yaml' )
        cfg_finetuning  = remove_unselected_rl_algo_args(cfg_finetuning)
    else: cfg_finetuning = {}

    # transfer some configs from base to subconfigs
    cfg_base, cfg_teacher, cfg_student, cfg_finetuning = transfer_args_to_subconfigs(cfg_base, cfg_teacher, cfg_student, cfg_finetuning)

    # add all configs into base
    cfg_base['student'] = cfg_student
    if "teacher_learn" in list_actions:    
        cfg_base['teacher'] = cfg_teacher
    if "student_finetune" in list_actions:
        cfg_base['finetuning'] = cfg_finetuning

    return cfg_base
