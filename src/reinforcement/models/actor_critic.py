from itertools import chain
import math
from abc import ABC, abstractmethod
from typing import Tuple, Union

import torch
from torch import nn
from torch.nn import functional  as F
from torch_geometric import nn as gnn

from src.reinforcement.models.utils import masked_mean, masked_softmax, masked_sigmoid
from src.reinforcement.models.layers import (SummaryModule, TransformerEncoder, PE, PE_ARF,
                                             MaskedAdditiveAttention)


class ActorBase:
    def __init__(self) -> None:
        pass
    
class CriticBase:
    def __init__(self) -> None:
        pass

class ActorCriticBase(nn.Module):
    def __init__(self, is_multi_agent: bool, has_continuous_actions: bool, 
                 has_stochastic_policy: bool, has_cost_value: bool = False,
                 use_hard_softmax: bool = False) -> None:
        
        super().__init__()
        self._is_multi_agent = is_multi_agent
        self._has_continuous_actions = has_continuous_actions
        self._has_stochastic_policy = has_stochastic_policy
        self._has_cost_value = has_cost_value
        self._use_hard_softmax = use_hard_softmax
    
    @property
    def is_multi_agent(self):
        # Remain compatible with pre-trained models
        # using previous implementation
        if not hasattr(self, "_is_multi_agent"):
            return False
        
        return self._is_multi_agent
    
    @property
    def has_continuous_actions(self):
        # Remain compatible with pre-trained models
        # using previous implementation
        if not hasattr(self, "_has_continuous_actions"):
            return False
        
        return self._has_continuous_actions
    
    @property
    def has_stochastic_policy(self):
        # Remain compatible with pre-trained models
        # using previous implementation
        if not hasattr(self, "_has_stochastic_policy"):
            return True
        
        return self._has_stochastic_policy
    
    @property
    def has_cost_value(self):
        # Remain compatible with pre-trained models
        # using previous implementation
        if not hasattr(self, "_has_cost_value"):
            return False
        
        return self._has_cost_value
    
    @property
    def use_hard_softmax(self):
        # Remain compatible with pre-trained models
        # using previous implementation
        if not hasattr(self, "_use_hard_softmax"):
            return False
        
        return self._use_hard_softmax
    

class MixingNetworkBase(nn.Module, ABC):
    def __init__(self, is_state_action_value_function: bool = True) -> None:
        super().__init__()
        self._is_state_action_value_function = is_state_action_value_function

    @property
    def is_state_action_value_function(self):
        # Remain compatible with pre-trained models
        # using previous implementation
        if not hasattr(self, "_is_state_action_value_function"):
                return True
            
        return self._is_state_action_value_function

    @abstractmethod
    def forward(self, local_values: torch.Tensor, local_actions: torch.TensorType, 
                local_observation_aggregates: torch.Tensor) -> torch.Tensor:
        pass
    

class PointerActorCritic(ActorCriticBase):
    def __init__(self, obs_size: int, act_size: int, emb_size: int, sim_scaling: int = 100, 
                 pomdp: bool = False, use_act_enc: bool = True, enc_type: str = "PE-ARF",
                 has_stochastic_policy: bool = True):
        """PointerActorCritic network that processes inputs sampled 
        from the environment and produces a policy output pi (actor) and the 
        value function V (critic).

        @param obs_size: Size (dimensionality) of the incoming observation features
        @param act_size: Size (dimensionality) of the incoming action features
        @param emb_size: Size (dimensionality) of the embedding
        @param sim_scaling: Scaling factor for similarity encoding N = floor(sim * s), defaults to 100
        @param use_act_enc: Defines whether encoding mechanism should be used for 
                            action features, defaults to True
        @param enc_type: Specification of encoding mechanism that should be used for 
                         positional encoding, one of ("PE-ARF", "PE")
        """
        super().__init__(is_multi_agent=False, has_continuous_actions=False, 
                         has_stochastic_policy=has_stochastic_policy, 
                         has_cost_value=False)
        # Size parameters
        self.obs_size = obs_size
        self.action_size = act_size
        self.emb_size = emb_size
        self.sim_scaling = sim_scaling
        self.use_act_enc = use_act_enc
        self.enc_type = enc_type
        self.pomdp = pomdp
        
        self.attn_weights = []
        self.q = None
        
        # Observation embedding
        if not pomdp:
            self.obs_embedding = nn.Sequential(nn.Linear(obs_size, emb_size), nn.ReLU(),
                                               nn.Linear(emb_size, emb_size))
        else:
            self.lstm_obs_embedding = nn.LSTMCell(obs_size, emb_size)
            self.obs_embedding = nn.Sequential(nn.Linear(emb_size, emb_size), nn.ReLU(),
                                               nn.Linear(emb_size, emb_size))

        # Action embedding
        self.act_embedding = nn.Sequential(nn.Linear(act_size, emb_size), nn.ReLU(),
                                           nn.Linear(emb_size, emb_size)) 

        # Positional encoding
        self.pos_encoding = PE_ARF(emb_size, scaling=sim_scaling + 1) \
                            if enc_type == "PE-ARF" \
                            else PE(emb_size, scaling=sim_scaling + 1)
        
        # Shared network branch
        self.sdpa1 = TransformerEncoder(emb_size)
        self.sdpa2 = TransformerEncoder(emb_size)
        self.sdpa3 = TransformerEncoder(emb_size)
    
        self.attention_pi = MaskedAdditiveAttention(emb_size)
        self.attention_v = MaskedAdditiveAttention(emb_size)

        for m in self.modules():
            self._init_weights(m)


    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.orthogonal_(m.weight, gain=torch.rand([1]))


    def forward(self, obs: torch.Tensor, act: torch.Tensor, sim: torch.Tensor,
                act_mask: torch.Tensor = None, hidden = None) -> torch.Tensor:
        """Forward pass of the pointer policy net. Takes a single set ob observation features 
        of shape [n_batch, n_features] and action features of shape [n_batch, max_actions, n_features]
        together with a batch tensor of size [n_batch * n_actions] and padding mask of shape
        [n_batch, max_actions] and produces both an probability vector of shape [n_batch, max_actions] 
        as well as values for each element of the batch of shape [n_batch, 1].

        @param obs: Set of observation features of size [n_batch, n_features] sampled from 
                    the reinforcement learning environment
        @param act: Tensor containing all action features corresponding to the possible node 
                    transitions given the current observation.
        @param sim: Cosine similarities between current track segment and next track candidates 
                     [n_batch, max_actions].
        @param padding_mask: Masking vector of shape [n_batch, max_actions] where each value of 
                     batch dim is set to true if it doesn't contain an actual action and 
                     is only padded to match the tensor dim., defaults to None
        
        @return: Returns policy pi as a probability vector of shape [n_batch, max_actions]
                 and value function (V) of shape [n_batch, 1].
        """
        act_emb = self.act_embedding(act)
        
        if not self.pomdp:
            obs_emb = self.obs_embedding(obs)
        else:
            h1, c1 = self.lstm_obs_embedding(obs, (hidden[:,0,:], hidden[:,1,:]))
            hidden = torch.stack((h1, c1), dim=1)
            obs_emb = self.obs_embedding(h1)

        enc, self.q = self.pos_encoding(sim, obs_emb, act_emb, act_mask)
        
        if self.use_act_enc:
            act_emb = act_emb + enc
        
        act_emb, w1 = self.sdpa1(act_emb, act_mask)
        act_emb, w2 = self.sdpa2(act_emb, act_mask)
        act_emb, w3 = self.sdpa3(act_emb, act_mask)
        
        self.attn_weights = [w1, w2, w3]

        attn_weights_pi = self.attention_pi(act_emb, obs_emb, act_mask)
        pi = masked_softmax(attn_weights_pi, act_mask)

        attn_weights_v = self.attention_v(act_emb, obs_emb,act_mask)
        v  = masked_mean(attn_weights_v, act_mask)
        
        return pi, v, hidden, None
    
    
class PointerActorCriticMARL(ActorCriticBase):
    def __init__(self,obs_size: int, act_size: int, emb_size: int, use_hard_softmax: bool, 
                 has_stochastic_policy: bool, share_critic_parameters: bool) -> None:
        
        super().__init__(is_multi_agent=True, has_continuous_actions=False,
                         has_stochastic_policy=has_stochastic_policy, 
                         use_hard_softmax=use_hard_softmax)
        
        self.obs_size = obs_size
        self.action_size = act_size
        self.emb_size = emb_size
        
        self.attn_weights = []
        self.q = None
        
        self.obs_embedding = nn.Sequential(nn.Linear(obs_size, emb_size), nn.ReLU(),
                                           nn.Linear(emb_size, emb_size))
        
        self.act_embedding = nn.Sequential(nn.Linear(act_size, emb_size), nn.ReLU(),
                                           nn.Linear(emb_size, emb_size)) 

        self.pos_encoding = PE_ARF(emb_size, scaling=100.0 + 1)
        
        self.share_parameters = share_critic_parameters
        if not self.share_parameters:
            self.obs_embedding_c = nn.Sequential(nn.Linear(obs_size, emb_size), nn.ReLU(),
                                           nn.Linear(emb_size, emb_size))
        
            self.act_embedding_c = nn.Sequential(nn.Linear(act_size, emb_size), nn.ReLU(),
                                           nn.Linear(emb_size, emb_size)) 
            
            self.pos_encoding_c = PE_ARF(emb_size, scaling=100.0 + 1)
        
        self.attention_pi = MaskedAdditiveAttention(emb_size, noisy_linear=not has_stochastic_policy)

        #if orthogonal_init:
        for m in self.modules():
            self._init_weights(m)


    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.orthogonal_(m.weight, gain=torch.nn.init.calculate_gain("relu"))

            
    def forward(self, obs_feat: torch.Tensor, act_feat: torch.Tensor, 
                sim: torch.Tensor, act_mask: torch.Tensor = None, 
                agent_mask: torch.Tensor = None, hidden = None, 
                tau: float = 1) -> torch.Tensor:
        
        mask = act_mask if agent_mask == None else (agent_mask.unsqueeze(-1) | act_mask) 
        
        act_emb = self.act_embedding(act_feat)
        obs_emb = self.obs_embedding(obs_feat)
        
        enc, _ = self.pos_encoding(sim, obs_emb, act_emb, mask)    
        act_emb = act_emb + enc

        if not self.share_parameters:
            act_emb_c = self.act_embedding_c(act_feat)
            obs_emb_c = self.obs_embedding_c(obs_feat)
            
            enc_c, _ = self.pos_encoding_c(sim, obs_emb_c, act_emb_c, mask)    
            act_emb_c = act_emb_c + enc_c
        else:
            obs_emb_c = obs_emb
            act_emb_c = act_emb


        attn_weights_pi = self.attention_pi(act_emb, obs_emb, act_mask)
        pi = masked_softmax(attn_weights_pi, act_mask, tau, self.use_hard_softmax)
                                
        return pi, None, obs_emb_c, act_emb_c
    
class QValueDecompositionNetwork(MixingNetworkBase):
    def __init__(self, dim: int, aggr: str, gamma: float) -> None:
        super().__init__(is_state_action_value_function=True)
        self.aggr = aggr
        self.gamma = gamma

        self.W = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(),
                               nn.Linear(dim, dim), nn.ReLU())
        
        self.mha1 = nn.MultiheadAttention(dim, num_heads=1, batch_first=True, add_bias_kv=False)
        self.mha2 = nn.MultiheadAttention(dim, num_heads=1, batch_first=True, add_bias_kv=False)

        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

        self.local_Qa_seq = nn.Linear(dim, 1)
        self.scale = nn.Linear(1, 1, bias=False)

        #if orthogonal_init:
        for m in self.modules():
            self._init_weights(m)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.orthogonal_(m.weight, gain=torch.nn.init.calculate_gain("relu"))

    def forward(self, obs_emb: torch.Tensor, act_emb: torch.Tensor, act_mask: torch.Tensor, 
                mu: torch.Tensor, agent_mask: torch.Tensor) -> torch.Tensor:
        
        x0 = obs_emb.unsqueeze(-2).repeat(*([1] * len(act_emb.shape[:-2])), act_emb.shape[-2], 1)

        x1 = act_emb
        if act_emb.ndim == 4: 
            b = act_emb.shape[0]
            identity_weights = torch.eye(b, device=act_emb.device).view(b, b, 1, 1, 1)
            weights = (1 - identity_weights) * self.gamma + identity_weights
            x1 = (weights * act_emb.unsqueeze(0)).sum(dim=1)
    
        x = x0 + x1

        x = F.pad(self.W(x), (0, 0, 0, 1, 0, 0), mode='constant', value=0)
        x = torch.sum(mu.unsqueeze(dim=-1) * x, dim=-2)

        x_,_ = self.mha1(x, x, x)
        x = self.ln1(torch.relu(x_) + x)
        x_,_ = self.mha2(x, x, x)
        x = self.ln2(torch.relu(x_) + x)

        local_Qa_attn = self.scale(- torch.sigmoid(self.local_Qa_seq(x))).squeeze(-1)
        if agent_mask != None:
            local_Qa_attn = local_Qa_attn * (~agent_mask)
        
        if self.aggr == "mean":
            return masked_mean(local_Qa_attn, agent_mask)
        elif self.aggr == "none":
            return local_Qa_attn
        else:
            raise NotImplementedError()


class ValueDecompositionNetwork(MixingNetworkBase):
    def __init__(self, dim: int, aggr: str) -> None:
        
        super().__init__(is_state_action_value_function=False)
        assert aggr in ["mean", "none"], "Invalid aggregation scheme"
        
        self.aggr = aggr
        self.ac_aggr = SummaryModule(dim, dim)
        self.local_hQa_seq = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(),
                                           nn.Linear(dim, dim), nn.ReLU())
        
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        
        self.mha1 = nn.MultiheadAttention(dim, num_heads=1, batch_first=True, add_bias_kv=False)
        self.mha2 = nn.MultiheadAttention(dim, num_heads=1, batch_first=True, add_bias_kv=False)
        self.local_Qa_seq = nn.Linear(dim, 1)
        self.scale = nn.Linear(1, 1, bias=False)

        for m in self.modules():
            self._init_weights(m)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.orthogonal_(m.weight, gain=torch.nn.init.calculate_gain("relu"))
        
    def forward(self, obs_emb: torch.Tensor, act_emb: torch.Tensor, act_mask: torch.Tensor,
                actions: torch.Tensor, agent_mask: torch.Tensor = None):
        
        mask = act_mask if agent_mask == None else (agent_mask.unsqueeze(-1) | act_mask)
        act_obs_aggr = self.ac_aggr(obs_emb, act_emb, mask)

        x = self.local_hQa_seq(act_obs_aggr)

        x_,_ = self.mha1(x, x, x)
        x = self.ln1(torch.relu(x_) + x)
        x_,_ = self.mha2(x, x, x)
        x = self.ln2(torch.relu(x_) + x)
        
        local_Qa_attn = self.scale(torch.tanh(self.local_Qa_seq(x))).squeeze(-1)
        if agent_mask != None:
            local_Qa_attn = local_Qa_attn * (~agent_mask)
        
        if self.aggr == "mean":
            return masked_mean(local_Qa_attn, agent_mask)
        elif self.aggr == "none":
            return local_Qa_attn
        else:
            raise NotImplementedError()
         

class TwinValueDecompositionNetwork(MixingNetworkBase):
    def __init__(self, base_network: MixingNetworkBase, **kwargs) -> None:
        super().__init__()
        self.vdn1 = base_network(**kwargs)
        self.vdn2 = base_network(**kwargs)
        
    def forward(self, obs_emb: torch.Tensor, act_emb: torch.Tensor, act_mask: torch.Tensor,
                actions: torch.Tensor, agent_mask: torch.Tensor = None, return_min: bool = True):
        q1 = self.vdn1(obs_emb, act_emb, act_mask, actions, agent_mask)
        q2 = self.vdn2(obs_emb, act_emb, act_mask, actions, agent_mask)
        
        if not return_min:
            return (q1, q2)
    
        q12 = torch.stack((q1, q2), dim=-1)
        return q12.min(dim=-1)[0]
    
    @property
    def action_dim_padded(self) -> int:
        return self.vdn1.action_dim_padded
        

def is_state_action_value_function(actor_critic: Union[MixingNetworkBase, Tuple[ActorCriticBase, MixingNetworkBase]]):
    if isinstance(actor_critic, list):
        return actor_critic[1].is_state_action_value_function
    
    return actor_critic.is_state_action_value_function


def has_factored_value_function(actor_critic: Union[ActorCriticBase, Tuple[ActorCriticBase, MixingNetworkBase]]):
    return (isinstance(actor_critic, list) and
            isinstance(actor_critic[0], ActorCriticBase) and
            isinstance(actor_critic[1], MixingNetworkBase))
    
    
def is_multi_agent(actor_critic: Union[ActorCriticBase, Tuple[ActorCriticBase, MixingNetworkBase]]):
    if has_factored_value_function(actor_critic):
        return actor_critic[0].is_multi_agent
    return actor_critic.is_multi_agent


def has_stochastic_policy(actor_critic: Union[ActorCriticBase, Tuple[ActorCriticBase, MixingNetworkBase]]):
    if has_factored_value_function(actor_critic):
        return actor_critic[0].has_stochastic_policy
    return actor_critic.has_stochastic_policy


def has_continuous_actions(actor_critic: Union[ActorCriticBase, Tuple[ActorCriticBase, MixingNetworkBase]]):
    if has_factored_value_function(actor_critic):
        return actor_critic[0].has_continuous_actions
    return actor_critic.has_continuous_actions


def has_cost_value(actor_critic: Union[ActorCriticBase, Tuple[ActorCriticBase, MixingNetworkBase]]):
    if has_factored_value_function(actor_critic):
        return actor_critic[0].has_cost_value
    return actor_critic.has_cost_value


def get_device(actor_critic: Union[ActorCriticBase, Tuple[ActorCriticBase, MixingNetworkBase]]):
    if has_factored_value_function(actor_critic):
        return next(actor_critic[0].parameters()).device
    
    return next(actor_critic.parameters()).device