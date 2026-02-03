import numpy as np
from copy import deepcopy
from itertools import chain
from typing import Callable, List, Optional, Tuple, Union

import torch
from torch import nn
from torch.optim import Adam, RMSprop
from torch.nn import functional as F
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

from src.utils.graph import TGraph
from src.utils.seeding import GroundTruthSeeding, TrackSeedingBase
from src.reinforcement.models.layers import NoisyLinear
from src.utils.eval import get_metrics_for_dataset
from src.utils.logging import CheckpointWriter, get_summary_writer_path
from src.reinforcement.models.safety import SafetyPolicyLayer
from src.reinforcement.environment import ParallelEnvironmentDataset
from src.reinforcement.algorithms.rewards import calculate_single_step_deflection_rewards
from src.reinforcement.algorithms.off_policy.replay import ExperienceReplayBuffer, get_agent_masks, get_network_features
from src.reinforcement.models.actor_critic import ActorCriticBase, MixingNetworkBase, has_factored_value_function, get_device
from src.reinforcement.sampling import (get_actions_from_deterministic_policy, get_distribution_from_policy, 
                                        stepwise_sample_trajectories, has_no_train_info, one_hot_with_invalid)


def soft_update_network_parameters(local_net: nn.Module, target_net: nn.Module, tau: float):
    for target_param, local_param in zip(target_net.parameters(), local_net.parameters()):
        target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)


def soft_update_target_network(local_actor_critic: Union[ActorCriticBase, Tuple[ActorCriticBase, MixingNetworkBase]], 
                          target_actor_critic: Union[ActorCriticBase, Tuple[ActorCriticBase, MixingNetworkBase]],
                          tau: float):
    if (has_factored_value_function(local_actor_critic) and
        has_factored_value_function(target_actor_critic)):
        
        soft_update_network_parameters(local_actor_critic[0], target_actor_critic[0], tau)
        soft_update_network_parameters(local_actor_critic[1], target_actor_critic[1], tau)
        return
    
    soft_update_network_parameters(local_actor_critic, target_actor_critic, tau)
    

def get_discrete_actions_from_deterministic_policy_batch(policy, agent_mask, act_seed_mask, action_kwargs, done=None):
    act = torch.zeros((policy.shape[0], policy.shape[1]), dtype=torch.long).to(policy.device)

    for i, (sp, mask, asm) in enumerate(zip(policy, agent_mask, act_seed_mask)):
        if done != None and done[i] == True:
            continue
        act_ = get_actions_from_deterministic_policy(sp[~mask], asm, **action_kwargs)
        act[i][:act_.shape[0]] = act_                
        
    return act, None, None


def get_safe_policy(policy, batch, safety_layer):
    #Prepare policy shape for safety layer 
    policy_shape = list(policy.shape)
    policy_shape[-1] += 1
    
    p = torch.zeros(policy_shape, device=policy.device)   
       
    agent_mask = batch["agent_mask"]
    p[~agent_mask] = get_distribution_from_policy(policy, 
                                                  batch["act_seed_mask"], 
                                                  batch["agent_mask"], 
                                                  safety_layer).probs
    return p


class MATD3GAgent:
    def __init__(self, actor_critic: Union[nn.Module, Tuple[nn.Module, nn.Module]], embedding_net: nn.Module, 
                 embedding_type: str, max_train_actions: int, replay_buffer_size: int, batch_size: int, update_freq: int,
                 lr: float, gamma: float, tau_step: float, actor_loss_scale: float, safety_layer: Optional[SafetyPolicyLayer] = None,
                 seeding: Callable[[TGraph], TrackSeedingBase] = lambda graph: GroundTruthSeeding(graph)):
        
        self.local_actor_critic  = actor_critic
        self.target_actor_critic = deepcopy(actor_critic)
        
        self.gamma = gamma
        self.seeding = seeding
        self.tau_step = tau_step
        self.batch_size = batch_size
        self.update_freq = update_freq
        self.actor_loss_scale = actor_loss_scale
        self.safety_layer  = safety_layer
        self.embedding_net = embedding_net
        self.embedding_type = embedding_type
        self.max_train_actions = max_train_actions
        self.replay_buffer_size = replay_buffer_size
        
        self.optim = RMSprop([dict(params=self.local_actor_critic[0].parameters(), lr=lr), 
                              dict(params=self.local_actor_critic[1].parameters(), lr=lr, weight_decay=1e-4)])
        
        self.summary_writer = SummaryWriter(get_summary_writer_path("matd3"))
        self.replay_buffer  = ExperienceReplayBuffer(capacity=replay_buffer_size, 
                                                    max_actions=self.max_train_actions, 
                                                    max_agents=self.max_train_actions,  
                                                    terminal_actions=True, #Only required for constrained but implemented for both cases to reduce changes
                                                    device=get_device(actor_critic))

    def _log_tensorboard_gradients(self, update_step, local_actor_critic: List[nn.Module]):
        for network in local_actor_critic:
            for name, value in network.named_parameters():
                if value.grad == None:
                    continue
                self.summary_writer.add_histogram(name + "/grad", value.grad.cpu(), update_step)

    def _log_tensorboard_metrics(self, step, r, nit_rew, nid_rew, 
                                 q_c_pi, critic_loss1, critic_loss2, actor_loss, entropy,
                                 sampled_transitions):
            
            self.summary_writer.add_scalar('Loss/actor', float(actor_loss), step)
            self.summary_writer.add_scalar('Loss/critic1', float(critic_loss1), step)
            self.summary_writer.add_scalar('Loss/critic2', float(critic_loss2), step)
            self.summary_writer.add_scalar('Reward', float(r.mean()), step)
            self.summary_writer.add_scalar('Policy/entropy', float(entropy), step)
            self.summary_writer.add_scalar('Value/Q_c', float(q_c_pi.mean()), step)
            
            self.summary_writer.add_scalar('Running/nit_mu', float(nit_rew.mean()), step)
            self.summary_writer.add_scalar('Running/nit_std', float(nit_rew.std()), step)
            self.summary_writer.add_scalar('Running/nid_mu', float(nid_rew.mean()), step)
            self.summary_writer.add_scalar('Running/nid_std', float(nid_rew.std()), step)
            
            self.summary_writer.add_scalar('Running/quot_mu', float(nit_rew.mean())/float(nid_rew.mean()), step)
            self.summary_writer.add_scalar('Running/quot_std', float(nit_rew.std())/float(nid_rew.std()), step)

            self.summary_writer.add_scalar("Transitions", sampled_transitions, step)


    def _log_tensorboard_val_performance(self, update_step: int, 
                                         val_dataset: ParallelEnvironmentDataset, 
                                         val_indices: np.ndarray):
        
        if (update_step % 200) != 0:
            return
        
        self.local_actor_critic[0].eval()
        self.local_actor_critic[1].eval()
        results_df = get_metrics_for_dataset(val_dataset, self.local_actor_critic, self.embedding_net, 
                                             self.safety_layer, val_indices, return_segment_accuracy=True,
                                             seeding=self.seeding)
        
        self.summary_writer.add_scalar("Val/pur", float(results_df["pur"].mean()), update_step)
        self.summary_writer.add_scalar("Val/eff", float(results_df["eff"].mean()), update_step)

        self.summary_writer.add_scalar("Val/acc_calo", float(results_df["acc_calo"].mean()), update_step)
        self.summary_writer.add_scalar("Val/acc_tracker", float(results_df["acc_nit"].mean()), update_step)

        self.local_actor_critic[0].train()
        self.local_actor_critic[1].train()


    def _write_actor_checkpoint(self, actor: nn.Module, checkpoint_writer: Optional[CheckpointWriter]):
        if checkpoint_writer != None:
            checkpoint_writer.append_checkpoint(self.local_actor_critic[0])

    def _normalize_rewards(self, r: torch.Tensor, batch: dict):
        nit_rew = self.replay_buffer.data_dict["reward"]._buffer[self.replay_buffer.data_dict["nit"]._buffer]
        nid_rew = self.replay_buffer.data_dict["reward"]._buffer[~self.replay_buffer.data_dict["nit"]._buffer]

        r_ = r.clone()
        #TODO: Normalization provides in contrast to Kortus et al.,2023 no benefit.
        #r_[batch["current"]["nit"]]   =  (r_[batch["current"]["nit"]]  - nit_rew.mean())/nit_rew.std()
        #r_[~batch["current"]["nit"]]  =  (r_[~batch["current"]["nit"]] - nid_rew.mean())/nid_rew.std()

        return r_, nit_rew, nid_rew


    def _weighted_critic_loss(self, q_c_ex, q_n_pi, r, done, nit) -> torch.Tensor:
        critic_loss1_a = F.mse_loss(q_c_ex[nit], (r + self.gamma * (1.0 - done.float()) * q_n_pi[0])[nit]) 
        critic_loss1_b = F.mse_loss(q_c_ex[~nit], (r + self.gamma * (1.0 - done.float()) * q_n_pi[0])[~nit]) 
        critic_loss2_a = F.mse_loss(q_c_ex[nit], (r + self.gamma * (1.0 - done.float()) * q_n_pi[1])[nit]) 
        critic_loss2_b = F.mse_loss(q_c_ex[~nit], (r + self.gamma * (1.0 - done.float()) * q_n_pi[1])[~nit]) 
        critic_loss1 = (critic_loss1_a + critic_loss1_b)
        critic_loss2 = (critic_loss2_a + critic_loss2_b)
        return critic_loss1, critic_loss2
    
    def train(self, dataset: ParallelEnvironmentDataset, iterations: int, 
              val_dataset: ParallelEnvironmentDataset, checkpoint_writer: Optional[CheckpointWriter], *args):

        if val_dataset != None:
            N = 25 #Only use a subset of data for validating the model
            val_indices = np.arange(len(val_dataset))
            val_indices = val_indices[::int(np.ceil( len(val_indices) / N ))]

        update_step = 0

        a_dim = self.max_train_actions + 1 #max_train_actions + terminal action
        
        self.local_actor_critic[0].train()
        self.local_actor_critic[1].train()
        self.target_actor_critic[0].eval() #Do not update internal aggregates of layers such as batch norm
        self.target_actor_critic[1].eval() #Do not update internal aggregates of layers such as batch norm

        sampled_transitions = 0

        sample_kwargs = {"max_tracks": self.max_train_actions, "max_actions": self.max_train_actions, "no_grad": True, 
                         "full_rollout": True, "yield_last": True, "safety_layer": self.safety_layer, "action_noise": None,
                         "seeding_fn": self.seeding}
        
        def sample_parameter_noise(actor_critic: nn.Module):
            for paramter in actor_critic.modules():
                if isinstance(paramter, NoisyLinear):
                    paramter.sample_noise()

        def remove_parameter_noise(actor_critic: nn.Module):
            for paramter in actor_critic.parameters():
                if isinstance(paramter, NoisyLinear):
                    paramter.remove_noise()

        while True:
            
            env = dataset.sample()
            stepwise_gen = stepwise_sample_trajectories(env, self.local_actor_critic, self.embedding_net, **sample_kwargs)
            
            for step in stepwise_gen:
                sampled_transitions += 1
                sample_parameter_noise(self.local_actor_critic[0])
                
                #No state and action information available for finished episodes
                if step["seed"] != None and has_no_train_info(step["seed"], step["done"]): continue
                
                #No state and action information available for finished episodes
                if not step["done"].all():        
                    step["reward"]    = calculate_single_step_deflection_rewards(step["o_pos"], step["c_pos"], step["a_pos"]).mean()
                    step["act_probs"] = one_hot_with_invalid(step["act"], a_dim)
                    step["nit"]       = env.graph.next_is_tracker[step["obs"]].any()
                else: 
                    step["reward"], step["act_probs"], step["nit"] = [None] * 3
                    
                step["done"] = step["done"].all()
                self.replay_buffer.update(**step)
                
                if self.replay_buffer.can_sample_n(self.batch_size):
                    remove_parameter_noise(self.local_actor_critic[0])

                    action_kwargs = {"safety_layer": self.safety_layer, "action_noise": None}

                    self.optim.zero_grad()
                    
                    batch = self.replay_buffer.sample(self.batch_size)
                    
                    done: torch.Tensor = batch["next"]["done"]
                    r:    torch.Tensor = batch["current"]["reward"]
                    nit:  torch.Tensor = batch["current"]["nit"]
                    r_, nit_rew, nid_rew = self._normalize_rewards(r, batch)
                                                             
                    agent_mask_c, agent_mask_n = get_agent_masks(batch)
                    act_seed_mask_n = batch["next"]["act_seed_mask"]
                    one_hot_c = batch["current"]["act_probs"]

                    features_n = get_network_features(batch, "next")
                    features_c = get_network_features(batch, "current")
                    
                    #Set tau if not constrained
                    tau = 1 if self.safety_layer else 1 
                    policy_c, _, obs_emb_cl, act_emb_cl = self.local_actor_critic[0](**features_c, tau=tau)
                    categorical_c = get_safe_policy(policy_c, batch["current"], self.safety_layer) \
                          if self.safety_layer \
                          else F.pad(input=policy_c, pad=(0,  1), mode='constant', value=0) #Pad invalid actions
     
                    
                    q_c_pi: torch.Tensor = self.local_actor_critic[1](obs_emb_cl, act_emb_cl, features_c["act_mask"], 
                                                                      categorical_c, agent_mask_c) #grad w.r.t a
                    q_c_ex: torch.Tensor = self.local_actor_critic[1](obs_emb_cl, act_emb_cl, features_c["act_mask"], 
                                                                      one_hot_c, agent_mask_c) #no grad w.r.t a
                    
                    with torch.no_grad():   
                        policy_n, _, obs_emb_n, act_emb_n = self.target_actor_critic[0](**features_n)
                        actions_nt, _, _ = get_discrete_actions_from_deterministic_policy_batch(
                            policy_n, agent_mask_n, act_seed_mask_n, 
                            action_kwargs, done)
                        
                        one_hot_n_target = one_hot_with_invalid(actions_nt, a_dim).float()

                        q_n_pi = self.target_actor_critic[1](obs_emb_n, act_emb_n, features_n["act_mask"], 
                                                             one_hot_n_target, agent_mask_n, return_min=False) #no grad w.r.t a
                    
                    sample_parameter_noise(self.local_actor_critic[0])
                    actor_loss = - q_c_pi.mean()
                    critic_loss1, critic_loss2 = self._weighted_critic_loss(q_c_ex, q_n_pi, r_, done, nit)
                    entropy = Categorical(policy_c[~agent_mask_c]).entropy().mean()

                    loss =  (actor_loss * self.actor_loss_scale) * float(update_step % self.update_freq == 0) + (critic_loss1 + critic_loss2)
                    loss.backward()
                    
                    torch.nn.utils.clip_grad_norm_(self.local_actor_critic[0].parameters(), 0.5)
                    torch.nn.utils.clip_grad_norm_(self.local_actor_critic[1].parameters(), 0.5)

                    self.optim.step()
                    update_step += 1
                    
                    if update_step % self.tau_step == 0:
                        soft_update_target_network(self.local_actor_critic, self.target_actor_critic, 1)

                    self._write_actor_checkpoint(self.local_actor_critic[0], checkpoint_writer)
                    if val_dataset != None:
                        self._log_tensorboard_val_performance(update_step, val_dataset, val_indices)
                    self._log_tensorboard_metrics(update_step, r, nit_rew, nid_rew, 
                                                  q_c_pi, critic_loss1, critic_loss2, actor_loss, entropy,
                                                  sampled_transitions)

                    if update_step == iterations:
                        return None, self.summary_writer.log_dir