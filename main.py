import os
import copy

from utils.utils import set_seed, select_device, load_global_config
from utils.utils_environment import load_env, sync_vec_normalize, print_env_stats
from utils.utils_evaluate import evaluate_policy_masked
from utils.utils_video_recording import record_video

import torch
import gymnasium as gym

# load possible model
from models.ANN_models import MLP, RNN
from models.SNN_models import SNN
from stable_baselines3.common.vec_env import VecNormalize

# logger
from utils.utils_logger import build_logger

# import teacher script
from policy_rl_training.main_rl_training import PolicyRLTraining

# import student script
from policy_distillation.main_distillation import PolicyDistillation

__dict_model__ = {
    'snn': SNN, 
    'rnn': RNN, 
    'mlp': MLP
}

class NeuroRL:
    def __init__(self, 
                 config: dict, 
                 verbose: bool = False
                ):

        # storing the config
        self.config = config
        # set the seed based on config
        set_seed(self.config['seed'])
        # select the device
        self.device = select_device(None, self.config)

        # ======================
        # 1. Generate logger and environment
        # ======================
        ### Logger
        self.logger = build_logger(self.config, phase=self.config['logger'].get("wandb_phase", 'curriculum'), 
                                   enable_wandb=self.config['logger'].get("enable_wandb", False), 
                                   run_name = self.config['logger'].get("run_name", None),
                                   project=self.config['logger'].get("wandb_project", 'mosaic_rl'), 
                                   group=self.config['logger'].get("wandb_group", 'single_run'), 
                                   mode=self.config['logger'].get("wandb_mode", 'online'))
        
        ### --- Teacher path (for dataset + optional vecnorm stats) ---
        self.env, self.env_eval = self.load_train_eval_env()
        print('\n\n----------------------------')
        print('== ENVIRONMENT STATS ==')
        print_env_stats(self.env, env_id=self.config['env_id'])
        print_env_stats(self.env_eval, env_id=self.config['env_id'], type='Validation')


        # ======================
        # 2. Generate models
        # ======================
        if verbose: 
            print('\n\n----------------------------')
            print('== GENERATING MODEL (student and finetuning)')
        # define model for student and finetune
        # by convention, we define the model according to the student config
        if isinstance( self.env.action_space, gym.spaces.Discrete ):
            action_mode = 'discrete'
            self.in_size, self.out_size = self.env.observation_space.shape[0], self.env.action_space.n
        else:
            action_mode = 'continuous'
            self.in_size, self.out_size = self.env.observation_space.shape[0], self.env.action_space.shape[0]
        model_class = __dict_model__[ self.config['student_type'] ]
        model_to_compile = model_class(
            in_size=self.in_size, out_size=self.out_size, device=self.device,
            action_mode = action_mode,
            env_id = self.config['env_id'],
            env = self.env,
            **self.config['student']['network_params']['policy_kwargs']
        )
        self.model = model_to_compile  #torch.compile(model_to_compile, mode="reduce-overhead")
        if verbose: 
            print('-- Model stats:')
            print( self.model )
        ### generate the best student model
        self.model_best = copy.deepcopy(self.model)
        self.model_best_reward = -float('inf')

        # list of all actions in the curriculum - selected in base_config.yaml or in the sweep config
        list_of_actions = [list(action.keys())[0] for action in self.config['curriculum']]


        # ======================
        # 3. Teacher
        # ======================
        if ('teacher_learn' in list_of_actions):

            if verbose: 
                print('\n\n----------------------------')
                print('== GENERATING MODEL (for the teacher)')
            if 'network_params' in self.config['teacher']: 
                teacher_model_kwargs = self.config['teacher']['network_params']

            elif self.config['teacher']['rl_algo'] + '_network_params' in self.config['teacher']:
                teacher_model_kwargs = self.config['teacher'][self.config['teacher']['rl_algo'] + '_network_params']
            
            else:
                teacher_model_kwargs = {}
                print('Using defaults network config for teacher model')
            model_to_compile_teacher = MLP( # TODO: for now it's a MLP, it might be an arbitrary net in the future
                in_size=self.in_size, out_size=self.out_size, device=self.device,
                action_mode=action_mode,
                env_id=self.config['env_id'],
                env = self.env,
                **teacher_model_kwargs,
            )
            self.model_teacher = model_to_compile_teacher

            if verbose: print('\nINITIALIZING TEACHER CLASS')
            self.Teacher = PolicyRLTraining(env=self.env, 
                                        env_eval=self.env_eval,
                                        env_id = self.config['env_id'],
                                        config=self.config['teacher'], 
                                        logger=self.logger,
                                        mu_logstd_net=self.model_teacher,
                                        mu_logstd_net_student=self.model, # TODO: change name...
                                        device=self.device) # TODO: now it only works well on CPU
            print('-- Teacher Model stats:')
            print( self.model_teacher )


        # ======================
        # 4. Student training
        # ======================
        if 'student_learn' in list_of_actions:
            if verbose: 
                print('\n\n----------------------------')
                print('== INITIALIZING STUDENT CLASS')
            self.Student = PolicyDistillation(env=self.env_eval,
                                            model=self.model, 
                                            config=self.config['student'], 
                                            logger=self.logger,
                                            device=self.device,
                                            model_best=self.model_best,
                                            )


        # ======================
        # 5. Finetuning
        # ======================
        if 'student_finetune' in list_of_actions:
            if verbose: 
                print('\n\n----------------------------')
                print('INITIALIZING FINETUNING CLASS')
            # TODO: refine the finetuning config
            self.Finetuning = PolicyRLTraining(env=self.env,
                                env_eval=self.env_eval,
                                env_id = self.config['env_id'],
                                config=self.config['finetuning'],  # TODO: change this to finetuning params!
                                logger=self.logger,
                                mu_logstd_net=self.model, # NOTE I am using the student network here!
                                mu_logstd_net_student=self.model, # TODO: change name... 
                                device=self.device,
                                finetune_flag=True,
                                )

        # ======================
        # 6. Curriculum commands
        # ======================
        self._commands = {}
        if 'teacher_learn' in list_of_actions: self._commands['teacher_learn'] = self.Teacher
        if 'student_learn' in list_of_actions: self._commands['student_learn'] = self.Student
        if 'student_finetune' in list_of_actions: self._commands['student_finetune'] = self.Finetuning

    
    def load_train_eval_env(self):

        # 1. Training env (updates normalization)
        self.env = load_env(
            env_id=self.config['env_id'],
            training=True,
            **self.config['env_params'],
            seed=self.config['seed'],
        )

        # 2. Evaluation env (frozen normalization)
        eval_seed = int(self.config['seed']) + 12345 # adding an offset to the seed 
        self.env_eval = load_env(
            env_id=self.config['env_id'],
            training=False,
            **self.config['env_params'],
            seed=eval_seed,
        )
        return self.env, self.env_eval
    
    def load_best_teacher(self):
        if os.path.exists( self.Teacher.path_log + f'/model.pth' ):
            state_dict = torch.load( self.Teacher.path_log + f'/model.pth', weights_only=False )
            self.Teacher.model.policy.load_state_dict(state_dict)
            self.model_teacher = self.Teacher.model.policy.actor.mu_logstd_net
            if os.path.exists( self.Teacher.path_log + f"/vec_normalize.pkl" ):
                self.env = VecNormalize.load( self.Teacher.path_log + f"/vec_normalize.pkl" , self.env )
                self.env_eval = VecNormalize.load( self.Teacher.path_log + f"/vec_normalize.pkl" , self.env_eval )
        else: print('Best Teacher model NOT FOUND!')

    def load_best_student(self):
        def load_best_finetuned():
            if os.path.exists( self.Finetuning.path_log + f'/model.pth' ):
                state_dict = torch.load( self.Finetuning.path_log + f'/model.pth', weights_only=False )
                self.Finetuning.model.policy.load_state_dict(state_dict)
                self.model = self.Finetuning.model.policy.actor.mu_logstd_net
                if os.path.exists( self.Finetuning.path_log + f"/vec_normalize.pkl" ):
                    self.env = VecNormalize.load( self.Finetuning.path_log + f"/vec_normalize.pkl" , self.env )
                    self.env_eval = VecNormalize.load( self.Finetuning.path_log + f"/vec_normalize.pkl" , self.env_eval )
            else: print('Best Finetuned model NOT FOUND!')
        
        def load_best_distilled():
            if os.path.exists( self.Student.checkpoint_path ) :
                checkpoint = torch.load(self.Student.checkpoint_path, map_location=self.device, weights_only=False)
                self.Student.model.load_state_dict(checkpoint['model_state_dict'])
                self.model = self.Student.model
                # load the teacher's env stats
                if 'cfg_teacher' in self.config['student_learn']: 
                    cfg_teacher = self.config['student_learn']['cfg_teacher']
                else: cfg_teacher = {}
                self.Student.load_teacher_env_and_data(cfg_teacher)
                sync_vec_normalize(self.env_eval, self.Student.env)
                sync_vec_normalize(self.env, self.Student.env)
        
        if hasattr(self, 'Student') and hasattr(self, 'Finetuning'):
            if self.Student.best_reward > self.Finetuning.best_reward: 
                load_best_distilled()
            else: load_best_finetuned()
        elif hasattr(self, 'Student'): load_best_distilled()
        elif hasattr(self, 'Finetuning'): load_best_finetuned()
        else: print('ERROR - no student model was found!')

    # ======================
    # 6. Evaluations
    # ======================
    def evaluate_agent(self, student=True, make_video=False):
        if student:
            model = self.model
            header = 'Student'
        else:
            model = self.model_teacher
            header = 'Teacher'
        self.env_eval.training = False

        # run the evaluation
        [reward_mean, reward_std], [mean_l, std_l] = evaluate_policy_masked(model, env=self.env_eval, 
                                                            rram_noise=self.config['student'].get('rram_noise', False),
                                                            return_agent_monitor=False)
        print(f"{header} Eval: Reward={reward_mean:.1f}±{reward_std:.1f}, Length={mean_l:.2f} +/- {std_l:.2f}")

        data_log = {
                        f"{header}/mean_reward" : float(reward_mean),
                        f"{header}/std_reward"  : float(reward_std),
                        f"{header}/mean_ep_length" : float(mean_l),
                    }
        self.logger.log_scalar( data_log, step=1 )

        # maybe run the video
        if make_video:
            record_video(self, config = self.config, student=student)

        return [reward_mean, reward_std], [mean_l, std_l]


    def learn(self):

        if self.config['curriculum'] is not None:
            print(self.config['curriculum'])
            for i, command_dict in enumerate(self.config['curriculum']):

                # execute each command with their argument
                (command, kwargs),  = command_dict.items()
                print('\n\n----------------------------')
                print(f'PHASE: "{command}" STARTING')

                ### Execute the command
                if command in ['teacher_learn', 'student_learn']:
                    self.env, self.env_eval = self._commands[command].learn(**kwargs, env=self.env, env_eval=self.env_eval )
                else: 
                    self.env, self.env_eval = self._commands[command].finetune_student(**kwargs, env=self.env, env_eval=self.env_eval )

                sync_vec_normalize(self.env_eval, self.env) # TODO: incorporate this into the learn funcs

                ### Test the agent 
                if command in ['student_learn', 'student_finetune']:
                    self.evaluate_agent(student=True, make_video=False)  # STUDENT EVAL
                else: 
                    self.evaluate_agent(student=False, make_video=False) # TEACHER EVAL

            ### Final agent evaluation
            print('\n\n+++ FINAL EVALUATION +++')
            list_actions = [k for elem in self.config["curriculum"] for k in elem]
            if 'teacher_learn' in list_actions:
                print('-- Teacher Evaluation:')
                self.evaluate_agent(student=False, make_video=self.config.get('make_video', False)) # TEACHER EVAL
            if any(k in list_actions for k in ("student_learn", "student_finetune")):
                print('-- Student Evaluation:')
                self.evaluate_agent(student=True, make_video=self.config.get('make_video', False))  # STUDENT EVAL

        else: print('\n\n-- No training phase activated!')


if __name__ == '__main__':

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env_id", type=str)
    parser.add_argument("--student_type", type=str, choices=["mlp", "rnn", "snn", "rsnn", "mosaic"])
    parser.add_argument("--gpu_id", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=None)
    args, _ = parser.parse_known_args()
    args = {k: v for k, v in args.__dict__.items() if v is not None} # remove unset args

    # ======================
    # 1. Import config
    # ======================
    # this hold info on the teacher, 
    # student and finetuning procedures
    cfg = load_global_config(args)

    ### 3 define the policy training class
    NRL = NeuroRL(config=cfg, verbose=cfg.get('verbose', False))
    NRL.learn()
    NRL.logger.finish()
