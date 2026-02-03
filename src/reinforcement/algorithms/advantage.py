from typing import Tuple, Union, List, Callable

import torch

from src.reinforcement.environment import ParallelEnvironment
from src.reinforcement.episodes import ParallelEpisodes
from src.reinforcement.algorithms.rewards import calculate_scattering_rewards


class ExpMovingAverage:
    def __init__(self, alpha: float) -> None:
        self._num_values = 0
        self._value: torch.Tensor = 0
        self._alpha = alpha
        
    def update(self, x: torch.Tensor) -> None:
        self._value = self._alpha * x + (1-self._alpha) * self._value \
            if self._num_values != 0 else x
            
        self._num_values += 1
    
    @property
    def value(self) -> torch.Tensor:
        return self._value


class GenAdvEstimator:
    def __init__(self, gae_gamma: float = 0.99, gae_lambda: float = 1, alpha: float = 1.0,
                 reward_norm: bool = True, indep_norm: bool = True,  clip_range: Tuple[int, int] = [-5000, 10]) -> None:
        """Implementation of the generalized advantage estimation algorithm by
        Schulman et al. (2018): 'HIGH-DIMENSIONAL CONTINUOUS CONTROL USING 
        GENERALIZED ADVANTAGE ESTIMATION' + additional exponential reward normalization
        and clipping with rolling exponential average filter.

        @param gae_gamma: Gamma factor, defaults to 0.99.
        @param gae_lambda: Lambda factor, defaults to 0.95.
        @param alpha: Weighting factor of exponential moving average.
        @reward_norm: Normalize estimated reward values to zero mean and unit variance.
        @param indep_norm: Determines whether rewards of different transitions should be 
                           normalized independently, defaults to True
        @param clip_range: Max and min range of reward clipping, defaults to [-10, 10]
        """
        self.ema_std = None
        self.ema_mu = None
        self.alpha = alpha
        self.gae_gamma = gae_gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.indep_norm = indep_norm
        self.reward_norm = reward_norm
        
        if self.indep_norm:
            self.exp_norm = {"d" : {"mu": ExpMovingAverage(alpha), "std": ExpMovingAverage(alpha)},
                             "t1": {"mu": ExpMovingAverage(alpha), "std": ExpMovingAverage(alpha)},
                             "t2": {"mu": ExpMovingAverage(alpha), "std": ExpMovingAverage(alpha)}}
        else:
            self.exp_norm = {"mu": ExpMovingAverage(alpha), "std": ExpMovingAverage(alpha)}
            
    
    def _calculate_advantages(self, episodes: ParallelEpisodes, rewards: torch.Tensor) -> torch.Tensor:
        values_raw = getattr(episodes, f"values_raw")
        adv = torch.zeros_like(values_raw)
        
        timesteps = rewards.shape[1]
        
        mask = episodes._create_property_mask(skip_seed=True, skip_first=False)
        
        # Buffer (single trajectory) [tPad,...,tPad, tT, tT-1,...,t1, t0]
        for i in range(timesteps):
            old_v = values_raw[:,i]   * ~mask[:,i]
            new_v = values_raw[:,i-1] * ~mask[:,i-1] \
                 if i > 0 else torch.zeros_like(values_raw[:,i])

            delta_t = rewards[:,i] + self.gae_gamma * new_v - old_v
            adv[:,i] = adv[:,i-1] * self.gae_gamma * self.gae_lambda + delta_t
            
        return adv
    
    
    def _expand_to_mask_shape(self, value: torch.Tensor, mask: torch.Tensor):
        value_expand = torch.zeros_like(mask).type(torch.bool)
        value_expand[~mask] = value
        return value_expand
    
    
    def _normalize(self, value: torch.Tensor, mu_aggr: ExpMovingAverage, std_aggr: ExpMovingAverage):
        mu = getattr(mu_aggr, "value", mu_aggr)
        std = getattr(std_aggr, "value", std_aggr)
        
        return (value - mu) / (std + 1e-10)
        
    
    def calculate_returns_and_advantages(self, env: ParallelEnvironment, episodes: ParallelEpisodes,
                                         reward_fn: Callable = calculate_scattering_rewards):
        
        rew_raw = reward_fn(env, episodes)
        mask = episodes._create_property_mask(skip_first=True, skip_seed=True)
        
        # Mask empty returns (zero values) in order to obtain accurate 
        # mean and std estimations
        rew_mask = rew_raw[~mask]
        rew_norm = torch.zeros_like(rew_raw)
        
        if self.reward_norm:
            if self.indep_norm:
                # Normalizes reward for detector -> detector & detector -> tracker & 
                # tracker -> tracker transitions independently.
                nit = env.graph.next_is_tracker[episodes.obs_indices]
                it = env.graph.is_tracker[episodes.obs_indices]
                
                nit_expand = self._expand_to_mask_shape(nit, mask)
                it_expand = self._expand_to_mask_shape(it, mask)
                
                rcm_d1, rcm_t1, rcm_t2 = (rew_mask[~nit], rew_mask[nit & ~it], rew_mask[nit & it]) 
                
                # Update mean and std estimates based on new sampled track candidates
                self.exp_norm["d"]["mu"].update(torch.mean(rcm_d1)) 
                self.exp_norm["d"]["std"].update(torch.std(rcm_d1))
                
                self.exp_norm["t1"]["mu"].update(torch.mean(rcm_t1))
                self.exp_norm["t1"]["std"].update(torch.std(rcm_t1))
                
                self.exp_norm["t2"]["mu"].update(torch.mean(rcm_t2))
                self.exp_norm["t2"]["std"].update(torch.std(rcm_t2))
                
                rew_norm[~mask & nit_expand & ~it_expand] = self._normalize(rcm_t1, self.exp_norm["t1"]["mu"], 
                                                                            self.exp_norm["t1"]["std"]) 
                                         
                rew_norm[~mask & nit_expand & it_expand] = self._normalize(rcm_t2, self.exp_norm["t2"]["mu"], 
                                                                           self.exp_norm["t2"]["std"])
                
                rew_norm[~mask & ~nit_expand] = self._normalize(rcm_d1, self.exp_norm["d"]["mu"], 
                                                                self.exp_norm["d"]["std"])
            else:
                self.mu = self.exp_norm["mu"].update(torch.mean(rew_mask))
                self.std = self.exp_norm["std"].update(torch.std(rew_mask))
                
                rew_norm[~mask] = self._normalize(rew_mask, self.exp_norm["mu"], 
                                                  self.exp_norm["std"])
        else:
            rew_norm = rew_raw
        
        adv = self._calculate_advantages(episodes, rew_norm)
        ret = adv + episodes.values_raw
        
        return ret, adv, rew_raw


    def assign_team_returns_and_advantages(self, envs: List[ParallelEnvironment], episodes: List[ParallelEpisodes],
                                           reward_fn: Callable = calculate_scattering_rewards):

        assert len(envs) == len(episodes), "|env| != |episodes|"
        
        team_rew_aggr  = lambda J, agent_mask: torch.nan_to_num(J.sum(dim=0)/(~agent_mask).sum(dim=0))
    
        flat_storage = {"d": [], "t1" : [], "t2" : []}
        obj_storage = {"r": [], "masks": [], "nits": [], "its": []}

        for env, ep in zip(envs, episodes):
            mask = ep._create_property_mask(skip_first=True, skip_seed=True)
            nit  = env.graph.next_is_tracker[ep.data_dict["indices"]] #Requires data_dict since obs_indices is already resorted
            it = env.graph.is_tracker[ep.data_dict["indices"]]
            
            obj_storage["masks"] += [mask]
            obj_storage["nits"] += [nit]
            obj_storage["its"] += [it]
            
            J = reward_fn(env, ep)
            setattr(ep, f"team_r", team_rew_aggr(J, mask))
            
            flat_storage["d"] += [J[~mask & ~nit]]
            flat_storage["t1"] += [J[~mask &  nit &  it]]
            flat_storage["t2"] += [J[~mask &  nit & ~it]]
            
            obj_storage["r"] += [J]
            
        data_d = torch.cat(flat_storage["d"])
        data_t1 = torch.cat(flat_storage["t1"])
        data_t2 = torch.cat(flat_storage["t2"])
        
        self.exp_norm["d"]["mu"].update(torch.mean(data_d)) 
        self.exp_norm["d"]["std"].update(torch.std(data_d))
        
        self.exp_norm["t1"]["mu"].update(torch.mean(data_t1)) 
        self.exp_norm["t1"]["std"].update(torch.std(data_t1))
        
        self.exp_norm["t2"]["mu"].update(torch.mean(data_t2)) 
        self.exp_norm["t2"]["std"].update(torch.std(data_t2))
        
        iter_group = zip(obj_storage["r"], obj_storage["masks"], 
                            obj_storage["nits"], obj_storage["its"],
                            episodes)
        
        for J, masks, nits, it, ep in iter_group:
            J[~masks &  nits &  it] = self._normalize(J[~masks &  nits &  it], 
                                                        self.exp_norm["t1"]["mu"], 
                                                        self.exp_norm["t1"]["std"])
            J[~masks &  nits & ~it] = self._normalize(J[~masks &  nits & ~it], 
                                                        self.exp_norm["t2"]["mu"], 
                                                        self.exp_norm["t2"]["std"])
            J[~masks & ~nits] = self._normalize(J[~masks & ~nits],  
                                                self.exp_norm["d"]["mu"], 
                                                self.exp_norm["d"]["std"])

            adv = self._calculate_advantages(ep, J)
            ret = adv + getattr(ep, f"values_raw") 
            
            getattr(ep, f"assign_returns")(ret)
            getattr(ep, f"assign_advantages")(adv)
                
        return episodes