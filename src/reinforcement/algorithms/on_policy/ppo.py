from math import pi
from itertools import chain
from typing import Optional, Tuple, Union
from abc import abstractmethod, ABC

from click import Option

from src.utils.logging import CheckpointWriter, get_summary_writer_path
from src.reinforcement.episodes import ParallelEpisodes
from src.reinforcement.algorithms.advantage import GenAdvEstimator
from src.reinforcement.algorithms.common import calculate_returns, explained_variance
from src.reinforcement.sampling import sample_trajectories, evaluate_actions
from src.reinforcement.environment import ParallelEnvironment, ParallelEnvironmentDataset

import torch
from torch import nn
from torch.optim.adam import Adam
from torch.nn import functional as F 
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ExponentialLR, StepLR


class BaseAgent(ABC):
    def __init__(self, actor_critic: Union[nn.Module, Tuple[nn.Module, nn.Module]], embedding_net: nn.Module, 
                 embedding_type: str, lr: float, gamma: float, step: int, tensorboard: Union[bool, str]):
        """Common shared implementation for all policy gradient based agents for 
        track reconstruction. 

        @param actor_critic: Actor/ actor_critic architecture containing either one of\
                             (shared -> actor  & critic, actor & critic, actor) networks.
        @param embedding_net: Embedding network for GNN based node embedding.
        @param tensorboard: Parameters for creating a tensorboard log (True -> default\
                            tensorboard log in runs, otherwise string containing path),\
                            defaults to None (no tensorboard log).
        """
        self.params = []
        self.actor_critic = actor_critic
        self.embedding_net = embedding_net
        self.embedding_type = embedding_type
      
        if isinstance(actor_critic, nn.Module):
            self.params = [self.actor_critic.parameters()]
        else:
            self.params = [self.actor_critic[0].parameters(), 
                           self.actor_critic[1].parameters()]
            
        if embedding_net is not None:
            self.params.append(embedding_net.parameters())
        
        self.optimizer = Adam(chain(*self.params), lr=lr)
        self.lr_scheduler = StepLR(self.optimizer, step, gamma)
            
        self.summary_writer = self._init_tensorboard(tensorboard)
        
            
    def _init_tensorboard(self, arg: Union[bool, str]) -> SummaryWriter:
        """Initializes a tensorboard SummaryWriter object for logging all 
        RL related metrics during training. Default path: runs/CURRENT_DATETIME_HOSTNAME

        @param arg: Initialization arguments, one of None (no tensorboard), True (tensor-
                    board log in default path), str (custom directory).
                    
        @return: Initialized Summary Writer object.
        """
        if arg is not None:
            return SummaryWriter(arg) \
                if isinstance(arg, str) \
                else SummaryWriter(get_summary_writer_path("ppo"))
        else:
            return None
    
    @abstractmethod
    def train(self):
        pass


class PPOAgent(BaseAgent):
    def __init__(self, actor_critic: Union[nn.Module, Tuple[nn.Module, nn.Module]],
                 embedding_net: nn.Module = None, embedding_type='act', lr: float = 1e-3, 
                 gamma: float = 0.5, step: int = 1000, clip_p: float = 0.2,  clip_v: float = 0.2,  epochs: int = 8, 
                 batch_size: int = 1024, v_loss_scale: float = 1, e_loss_scale: float = 0.01, 
                 gae_gamma: float = 0.99, gae_lambda: float=0.7, gae_alpha: float=1.0,
                 tensorboard: Union[bool, str] = None, reward_norm: bool = True):
        """_summary_

        :param actor_critic: _description_
        :param embedding_net: _description_, defaults to None
        :param embedding_type: _description_, defaults to 'act'
        :param lr: _description_, defaults to 1e-3
        :param gamma: _description_, defaults to 1
        :param step: _description_, defaults to 1000
        :param clip_p: _description_, defaults to 0.2
        :param clip_v: _description_, defaults to 0.2
        :param epochs: _description_, defaults to 8
        :param batch_size: _description_, defaults to 1024
        :param v_loss_scale: _description_, defaults to 1
        :param e_loss_scale: _description_, defaults to 0.01
        :param gae_gamma: _description_, defaults to 0.99
        :param gae_lambda: _description_, defaults to 0.7
        :param gae_alpha: _description_, defaults to 1.0
        :param tensorboard: _description_, defaults to None
        """
        super().__init__(actor_critic, embedding_net, embedding_type, 
                         lr, gamma, step, tensorboard)
        
        self.clip_p = clip_p
        self.clip_v = clip_v
        self.epochs = epochs
        self.batch_size = batch_size
        self.v_loss_scale = v_loss_scale
        self.e_loss_scale = e_loss_scale
        self.reward_norm = reward_norm
        self.gae = GenAdvEstimator(gae_gamma, gae_lambda, gae_alpha, reward_norm=reward_norm)
        
        
    def train(self, data: Union[ParallelEnvironment, ParallelEnvironmentDataset], 
              iterations: int, val_dataset: Optional[ParallelEnvironmentDataset] = None, 
              checkpoint_writer: Optional[CheckpointWriter] = None):
        
        step = 0
        
        if isinstance(data, ParallelEnvironment):
            env = data

        for _ in range(iterations):
            if isinstance(data, ParallelEnvironmentDataset):
                env: ParallelEnvironment = data.sample()
                env.last_n = 5

            with torch.no_grad():
                episodes = sample_trajectories(env, 
                                                actor_critic=self.actor_critic, 
                                                embedding_net=self.embedding_net, 
                                                embedding_type=self.embedding_type, 
                                                no_grad=True)
            
            adv, ret, ret_raw = self.gae.calculate_returns_and_advantages(env, episodes)

            episodes.assign_returns(ret)
            episodes.assign_advantages(adv)
            
            self.summary_writer.add_scalar('Total/return', ret_raw.mean(), step)
            
            for _ in range(self.epochs):
                for minibatch in episodes.iterate_minibatches_undersampled(env, self.batch_size):
                    self.optimizer.zero_grad()
                
                    values, log_probs, entropy = evaluate_actions(env, minibatch, self.actor_critic,
                                                                  embedding_net=self.embedding_net, 
                                                                  embedding_type=self.embedding_type)
                                
                    ratio = torch.exp(log_probs - minibatch["log_probs"])
                    clipped_ratio = torch.clamp(ratio, 1 - self.clip_p, 1 + self.clip_p)
                    
                    nit = env.graph.next_is_tracker[minibatch["obs"]]
                    n_layer_types = len(nit.unique())
                    
                    # Policy loss calculation
                    policy_loss_1 = minibatch["advantages"] * ratio
                    policy_loss_2 = minibatch["advantages"] * clipped_ratio
                    policy_loss_min = -torch.min(policy_loss_1, policy_loss_2)
                    
                    policy_loss_t = torch.nan_to_num(policy_loss_min[nit].mean(), 0.0)
                    policy_loss_n = torch.nan_to_num(policy_loss_min[~nit].mean(), 0.0)
                    
                    policy_loss = (policy_loss_t + policy_loss_n) / n_layer_types
                    
                    # Value clipping and value loss calculation
                    diff = values - minibatch["values"]
                    values_pred = minibatch["values"] + torch.clamp(diff, -self.clip_v, self.clip_v)
                   
                    value_loss_t = torch.nan_to_num(F.mse_loss(minibatch["returns"][nit], values_pred[nit]), 0.0)
                    value_loss_n = torch.nan_to_num(F.mse_loss(minibatch["returns"][~nit], values_pred[~nit]), 0.0)
                    value_loss = (value_loss_t + value_loss_n) / n_layer_types
                                  
                    entropy_loss_t = torch.nan_to_num(torch.mean(entropy[nit]), 0.0)
                    entropy_loss_n = torch.mean(entropy[~nit])       
                    entropy_loss = (entropy_loss_t + entropy_loss_n) / n_layer_types
                    
                    loss = policy_loss + self.v_loss_scale * value_loss - self.e_loss_scale * entropy_loss 

                    loss.backward()
                    nn.utils.clip_grad.clip_grad_norm_(chain(*self.params), 0.5)
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    
                    # Clipping fraction and explained variance calculation for debugging purposes
                    clip_frac_policy = torch.mean((torch.abs(ratio - 1) > self.clip_p).float()).item()
                    clip_frac_value = torch.mean((torch.abs(values - minibatch["values"]) > self.clip_v).float()).item()
                    exp_variance = explained_variance(episodes)

            if self.summary_writer is not None:
                self.summary_writer.add_scalar('Policy/loss', policy_loss, step)
                self.summary_writer.add_scalar('Policy/loss_t', policy_loss_t, step)
                self.summary_writer.add_scalar('Policy/loss_n', policy_loss_n, step)
                self.summary_writer.add_scalar('Policy/clip', clip_frac_policy, step)
                self.summary_writer.add_scalar('Policy/entropy', entropy_loss, step)
                self.summary_writer.add_scalar('Policy/entropy_t', entropy_loss_t, step)
                self.summary_writer.add_scalar('Policy/entropy_n', entropy_loss_n, step)
                self.summary_writer.add_scalar('Critic/loss', value_loss, step)
                self.summary_writer.add_scalar('Critic/loss_t', value_loss_t, step)
                self.summary_writer.add_scalar('Critic/loss_n', value_loss_n, step)
                self.summary_writer.add_scalar('Critic/estimate', values.mean(), step)
                self.summary_writer.add_scalar('Critic/clip', clip_frac_value, step)
                self.summary_writer.add_scalar('Total/loss', loss, step)
                self.summary_writer.add_scalar('Total/exp_var', exp_variance, step)
            
            step += 1
            
            self.summary_writer.add_scalar('Total/learning_rate', self.lr_scheduler.get_last_lr()[0], step)
                
        return None, self.summary_writer.log_dir