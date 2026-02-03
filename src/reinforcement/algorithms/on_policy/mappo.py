from typing import Optional, Tuple, Union
from itertools import chain

import numpy as np

import torch
from torch import nn
from torch.optim import Adam
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from src.reinforcement.models import actor_critic
from src.utils.eval import get_metrics_for_dataset
from src.utils.logging import CheckpointWriter, get_summary_writer_path
from src.reinforcement.algorithms.advantage import GenAdvEstimator
from src.reinforcement.environment import ParallelEnvironmentDataset
from src.reinforcement.sampling import sample_trajectories, evaluate_actions
from src.reinforcement.algorithms.rewards import calculate_deflection_rewards, calculate_scattering_rewards


class MAPPOAgent:
    def __init__(self, actor_critic: Union[nn.Module, Tuple[nn.Module, nn.Module]], embedding_net: nn.Module,
                  lr: float, gae_gamma: float, gae_lambda, gae_alpha: float,
                 clip_p: float, clip_v: float, v_loss_scale: float, e_loss_scale: float,
                 environments: int, epochs: int):
        
        if isinstance(actor_critic, nn.Module):
            actor_critic._is_multi_agent = True
        
        self.actor_critic = actor_critic
        self.embedding_net = embedding_net
        self.embedding_type = "act"

        self.clip_p = clip_p
        self.clip_v = clip_v
        self.v_loss_scale = v_loss_scale 
        self.e_loss_scale = e_loss_scale
        self.n_environments = environments
        self.n_epochs = epochs

        self.gae = GenAdvEstimator(gae_gamma, gae_lambda, gae_alpha)
        self.params = chain(*[m.parameters() for m in actor_critic]) if isinstance(actor_critic, list) else actor_critic.parameters()
        self.optimizer = torch.optim.RMSprop(self.params, lr=lr)
        self.summary_writer = SummaryWriter(get_summary_writer_path("mappo"))

        self.get_team_value = lambda values, agent_mask:  values.sum(dim=-1)/(~agent_mask).sum(dim=-1)
        self.get_team_adv   = lambda values, agent_mask: self.get_team_value(values, agent_mask)

        
    def _get_value_loss(self, transitions: dict, values: torch.Tensor, clip_v: float):
            
        agent_mask = transitions["agent_mask"]
        
        transitions["values"][agent_mask] = 0
        transitions["returns"][agent_mask] = 0
        values[agent_mask] = 0
        
        old_team_value = self.get_team_value(transitions["values"], agent_mask)
        team_value = self.get_team_value(values, agent_mask)
        
        diff = team_value - old_team_value
        team_value_pred = old_team_value + torch.clamp(diff, -clip_v, clip_v)
        
        team_returns = transitions["returns"].sum(dim=-1) / (~agent_mask).sum(dim=-1)
        
        return F.mse_loss(team_returns, team_value_pred) 
    

    def _get_policy_loss(self, transitions: dict, log_probs: torch.Tensor, clip_p: float):
        agent_mask = transitions["agent_mask"]
        
        transitions["advantages"][agent_mask] = 0
        transitions["log_probs"][agent_mask] = 0
        log_probs[agent_mask] = 0
        adv = transitions["advantages"]

        team_adv = self.get_team_adv(adv, agent_mask)

        old_team_log_probs = transitions["log_probs"].sum(dim=-1) 
        team_log_probs = log_probs.sum(dim=-1) 
        
        ratio = torch.exp(team_log_probs - old_team_log_probs)
        clipped_ratio = torch.clamp(ratio, 1 - clip_p, 1 + clip_p)

        return - torch.min(team_adv * ratio, team_adv * clipped_ratio).mean()
    

    def _log_tensorboard_val_performance(self, update_step: int, 
                                         val_dataset: ParallelEnvironmentDataset, 
                                         val_indices: np.ndarray):
        
        if isinstance(self.actor_critic, list):
            self.actor_critic[0].eval()
            self.actor_critic[1].eval()
        else:
            self.actor_critic.eval()

        results_df = get_metrics_for_dataset(val_dataset, self.actor_critic, self.embedding_net, 
                                             None, val_indices, return_segment_accuracy=True)
        
        self.summary_writer.add_scalar("Val/pur", float(results_df["pur"].mean()), update_step)
        self.summary_writer.add_scalar("Val/eff", float(results_df["eff"].mean()), update_step)

        self.summary_writer.add_scalar("Val/acc_calo", float(results_df["acc_calo"].mean()), update_step)
        self.summary_writer.add_scalar("Val/acc_tracker", float(results_df["acc_nit"].mean()), update_step)

        if isinstance(self.actor_critic, list):
            self.actor_critic[0].train()
            self.actor_critic[1].train()
        else:
            self.actor_critic.train()
    
        
    def train(self, dataset: ParallelEnvironmentDataset, iterations: int, 
              val_dataset: ParallelEnvironmentDataset, checkpoint_writer: Optional[CheckpointWriter]):
        
        sample_kwargs = dict(actor_critic=self.actor_critic, embedding_net=self.embedding_net, 
                             embedding_type=self.embedding_type, full_rollout=True, safety_layer=None,
                             evaluate=False, stochastic=True, no_grad=True, max_tracks=120)
        
        if val_dataset != None:
            N = 25 #Only use a subset of data for validating the model
            val_indices = np.arange(len(val_dataset))
            val_indices = val_indices[::int(np.ceil( len(val_indices) / N ))]

        sampled_transitions = 0
        
        for step in range(iterations):
            with torch.no_grad():  
                environments = [dataset.sample() for _ in range(self.n_environments)]
                episodes     = [sample_trajectories(env, **sample_kwargs) for env in environments]
                episodes     = self.gae.assign_team_returns_and_advantages(
                                    environments, episodes, 
                                    reward_fn=calculate_deflection_rewards)
                
                sampled_transitions += sum([e.transitions for e in episodes])

            for _ in range(self.n_epochs):
                self.optimizer.zero_grad()
                epoch_policy_loss, epoch_value_loss, epoch_entropy, epoch_rewards = 0, 0, 0, 0
            
                for i, (env, ep) in enumerate(zip(environments, episodes)): 
                    transitions = ep.get_batch_resampled(env, 2)
                    values, log_probs, entropies = evaluate_actions(env, transitions, self.actor_critic,
                                                                    embedding_net=None, 
                                                                    embedding_type="act",
                                                                    safety_layer=None)

                    policy_loss = self._get_policy_loss(transitions, log_probs, self.clip_p) /  len(episodes)
                    value_loss  = self._get_value_loss(transitions, values, self.clip_v) /  len(episodes)
                        
                    entropy = torch.mean(entropies) / len(episodes)
                    rewards = torch.mean(ep.team_r) / len(episodes)
                    
                    loss = (policy_loss + self.v_loss_scale * value_loss - self.e_loss_scale * entropy)
                    loss.backward() 

                    epoch_policy_loss += policy_loss.item()
                    epoch_value_loss += value_loss.item()
                    epoch_entropy += entropy.item()
                    epoch_rewards += rewards.item()

                nn.utils.clip_grad.clip_grad_norm_(chain(*self.params), 0.5)
                self.optimizer.step()
            
            self.summary_writer.add_scalar("Reward", float(epoch_rewards), step)
            self.summary_writer.add_scalar("Policy/entropy", float(epoch_entropy), step)
            self.summary_writer.add_scalar("Loss/actor",  float(epoch_policy_loss), step)
            self.summary_writer.add_scalar("Loss/critic", float(epoch_value_loss), step)
            self.summary_writer.add_scalar("Transitions", sampled_transitions, step)

            if checkpoint_writer != None:
                checkpoint_writer.append_checkpoint(self.actor_critic[0])

            if val_dataset != None and step % 200 == 0:
                self._log_tensorboard_val_performance(step, val_dataset, val_indices)

        return None, self.summary_writer.log_dir