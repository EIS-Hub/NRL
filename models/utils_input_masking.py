import torch

########################################
### ===    Masking the inputs    === ###
########################################

mask_input_dict = { # TODO: eliminate dependency on env version here!

    'CartPole-v1' : {
        'masked_velocity' : [1,3],
        'masked_position' : [0,2],
        None            : [],
    },
    'InvertedPendulum-v5' : {
        'masked_velocity' : [2,3],
        'masked_position' : [0,1],
        None            : [],
    },
    'InvertedDoublePendulum-v5' : {
        'masked_velocity' : [5,6,7],
        'masked_position' : [0,1,2,3,4],
        None            : [],
    },
    'HalfCheetah-v5' : {
        'masked_velocity' : list(range(8, 17)),
        'masked_position' : list(range(0, 8)),
        None: [],
    },
    'HalfCheetah-v4' : {
        'masked_velocity' : list(range(8, 17)),
        'masked_position' : list(range(0, 8)),
        None: [],
    },
    'Ant-v5': {
        'masked_velocity': list(range(13, 27)),
        'masked_position': list(range(0, 13)),
        None: [],
    },
    'Ant-v4': {
        'masked_velocity': list(range(13, 27)),
        'masked_position': list(range(0, 13)),
        None: [],
    },
    'Hopper-v5': {
        'masked_velocity': list(range(5, 11)),
        'masked_position': list(range(0, 5)),
        None: [],
    },
    'Hopper-v4': {
        'masked_velocity': list(range(5, 11)),
        'masked_position': list(range(0, 5)),
        None: [],
    },
    'Walker2d-v5': {
        'masked_velocity': list(range(8, 17)),
        'masked_position': list(range(0, 8)),
        None: [],
    },
    'Humanoid-v5': {
        'masked_velocity': list(range(22, 45)),
        'masked_position': list(range(0, 22)),
        None: [],
    },
    'HumanoidStandup-v5': {
        'masked_velocity': list(range(22, 45)),
        'masked_position': list(range(0, 22)),
        None: [],
    },
}


def get_input_mask(env_id, mask_input_type, in_size, device='cpu'):
    mask_input_dict_env = mask_input_dict[env_id]
    if mask_input_type is None:
        masked_input_idx = []
    elif mask_input_type in mask_input_dict_env.keys():
        masked_input_idx = mask_input_dict_env[mask_input_type]
    else:
        print(f"++ Masked Input configuration {mask_input_type} not supported. Use one of the following {mask_input_dict_env.keys()}.")
        masked_input_idx = []
    mask_input = torch.ones( in_size ).to(device=device)
    mask_input[masked_input_idx] = 0.
    return mask_input