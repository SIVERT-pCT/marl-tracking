from typing import List, Tuple
from abc import abstractproperty, abstractmethod

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler

from src.reinforcement.environment import ParallelEnvironment


class EpisodesBase:
    def __init__(self, full_rollout: bool = True, evaluate: bool = False):
        """Base implementation for sampled rollout trajectories as a baseline for individual implementations
        for single-agent RL and multi-agent RL.

        Parameters
        ----------
        full_rollout : bool, optional
            Full rollout of all particle trajectories in an environment, by default True
        discrete_actions : bool, optional
            Discrete action space for reconstruction (offset), by default False
        """
        self.data_dict = {
            "indices": [],
            "actions": [],
            "log_probs": [],
            "entropy": [],
            "values": [],
            "hidden": [],
            "done": [],
            "seed": [],
            "returns": None,
            "advantages": None
        }
        
        self._pad_keys = ["indices", "actions", "log_probs", 
                          "entropy", "values", "hidden", 
                          "done", "seed"]
        self._pad_val = [-1, -1, 0, 0, 0, 0, False, False]
        self._pad_val_finish = [-1, -1, 0, 0, 0, 0, True, False]
        self._train_only_keys = ["log_probs", "entropy", "values"]
        self._finished = None
        self._full_rollout = full_rollout
        self._evaluate = evaluate
        self._shuffled_indices = None
        self._finished = False
        self._transitions = 0
            
            
    def update(self, indices: torch.Tensor, actions: torch.Tensor, log_probs: torch.Tensor, 
               entropy: torch.Tensor, values: torch.Tensor,  hidden: torch.Tensor, 
               done: torch.BoolTensor, seed: torch.BoolTensor) -> None:
        """Update episodes representation by adding data of a new sampling step.

        Parameters
        ----------
        indices : torch.Tensor
            Observation indices of current time steps.
        actions : torch.Tensor
            Selected actions, determined by policy
        actions_cont: torch.Tensor
            Continuous actions (either None for discrete or [N-samples, 2] for continuous policy)
        log_probs : torch.Tensor
            log(p) determined using either softmax policy (under action a) or log(offset).
        entropy : torch.Tensor
            Entropy of policy.
        values : torch.Tensor
            Reward value estimates V_r(s) determined by value network.
        hidden : torch.Tensor
            Hidden representation of LSTM module (only for POMDP)
        done : torch.BoolTensor
            Done vector containing status of episodes for all parallel instances.
        seed : torch.BoolTensor
            Seeding vector containing seeding information for all parallel instances.
        """
        arg_dict = locals()  # Fetch the method locals (arguments) and remove self
        del arg_dict["self"] # since it doesn't contain any information about the episode

        self._transitions += 1
        
        for key, value in arg_dict.items():
            self._sanity_check(key, value)
            self.data_dict[key].insert(0, value)


    def finish(self, indices: torch.Tensor) -> None:
        """Last update of final indices after last traversal step.

        Parameters
        ----------
        indices : torch.Tensor
            Observation indices obtained after last traversal step (all done).
        """
        self.data_dict["indices"].insert(0, indices)
        for key, value in zip(self._pad_keys[1:], self._pad_val_finish[1:]):
            if (key in ["hidden"] and self.data_dict[key][0] == None or 
                (self._evaluate and key in self._train_only_keys)):
                continue
            
            self.data_dict[key].insert(0, torch.empty_like(self.data_dict[key][-1]).fill_(value))
        
        for key, val in zip(self._pad_keys, self._pad_val):
            if (key in ["hidden"] and self.data_dict[key][0] == None or
                (self._evaluate and key in self._train_only_keys)):
                continue
            
            self.data_dict[key] = pad_sequence(self.data_dict[key], batch_first=False, 
                                               padding_value=val)
            
        self._finished = True
            
    def assign_returns(self, returns: torch.Tensor) -> None:
        self._assign_values("returns", returns)
        
    
    def assign_advantages(self, advantages: torch.Tensor)  -> None:
        self._assign_values("advantages", advantages)
        
    def _sanity_check(self, key: str, value: torch.Tensor) -> None:
        if self._evaluate and key in self._train_only_keys:
            return
        
        if key in ["done", "seed"]:
            assert value.dtype == torch.bool, f"Type of {key} should be bool"
        elif key in ["indices", "actions"]:
            assert value.dtype == torch.long, f"Type of {key} should be long"
        elif key in ["hidden"]:
            assert (value == None or torch.is_floating_point(value)),f"Type of {key} should be none or float"
        else:
            assert torch.is_floating_point(value), f"Type of {key} should be float"
    
    
    def _assign_values(self, key, values) -> None:
        assert self._finished, "The episode must be finished before assigning advantages"
        assert values.shape == self.data_dict["values"].shape, "Invalid shape"
        self.data_dict[key] = values
     
    def _get_padding_mask(self) -> torch.BoolTensor:
        return self.data_dict["indices"] == -1

    def _split_trajectories(self, indices: torch.Tensor, mask: torch.BoolTensor) -> List[torch.Tensor]:
        count = torch.sum(~mask, dim=1)
        count = count[count != 0] # Mask empty trajectories
        return torch.split(indices[~mask], count.tolist())
           
    def _create_property_mask(self, skip_first: bool = True, skip_seed: bool = True):
        keep_first_mask = torch.ones_like(self.data_dict["done"]).bool()
        if not skip_first: 
            keep_first_mask[:,:-1] = self.data_dict["done"][:,:-1] & self.data_dict["done"][:,1:]
    
        mask = (self.data_dict["done"] & keep_first_mask)  | self._get_padding_mask()
        if skip_seed: mask = mask | self.data_dict["seed"]
        
        if skip_first:
            mask[:,0] = True
            
        return mask
    
    @property
    def full_rollout(self) -> bool:
        return self._full_rollout
        
    @property
    def values_raw(self) -> torch.Tensor:
        return self.data_dict["values"]

    
    @property
    def indices_raw(self) -> torch.Tensor:
        return self.data_dict["indices"]
    
    @property
    def trajectories(self) -> List[torch.Tensor]:
        mask = self._create_property_mask(skip_first=False, skip_seed=False)
        return self._split_trajectories(self.data_dict["indices"], mask)
    
    @property
    def entropy_trajectories(self) -> List[torch.Tensor]:
        mask = self._create_property_mask(skip_first=False, skip_seed=False)
        return self._split_trajectories(self.data_dict["entropy"], mask)
    
    @property
    def log_probs_trajectories(self) -> List[torch.Tensor]:
        mask = self._create_property_mask(skip_first=False, skip_seed=False)
        return self._split_trajectories(self.data_dict["log_probs"], mask)
    
    @property
    def transitions(self) -> int:
        return self._transitions
    
    @property
    @abstractmethod
    def obs_indices(self) -> torch.Tensor:
        pass
    
    @property
    @abstractmethod
    def old_obs_indices(self) -> torch.Tensor:
        pass
    
    @property
    @abstractmethod
    def log_probs(self) -> torch.Tensor:
        pass
    
    @property
    @abstractmethod
    def act_indices(self) -> torch.Tensor:
        pass
        
    @property
    @abstractmethod
    def values(self) -> torch.Tensor:
        pass
    
    @property
    @abstractmethod
    def returns(self) -> torch.Tensor:
        pass
    
    @property
    @abstractmethod
    def advantages(self) -> torch.Tensor:
        pass


class ParallelEpisodes(EpisodesBase):
        
    def iterate_minibatches(self, env: ParallelEnvironment, batch_size: int = 64, 
                            sampler = None) -> dict:
        """Python iterator used in order to loop over minibatches of sampled experience
        used for policy updates. 

        @param env: Parallel environment corresponding to the sampled episodes.
        @param batch_size: Number of elements in each minibatch, defaults to 64
        @param sampler: Torch sampler used in order to iterate minibatches, defaults to None
        
        @yields: Minibatch of sampled experience of policy updates.
        """
        
        indices = torch.ones_like(self.obs_indices).cumsum(dim=0) - 1
        loader = DataLoader(dataset=indices, batch_size=batch_size, sampler=sampler)
        for indices_batch in loader:
            minibatch = {"obs": self.obs_indices[indices_batch],
                         "old_obs": self.old_obs_indices[indices_batch],
                         "act": self.act_indices[indices_batch], 
                         "log_probs": self.log_probs[indices_batch], 
                         "hidden": None if self.data_dict["hidden"][0] is None else self.hidden[indices_batch],
                         "values":  None if self.data_dict["values"] is [] else self.values[indices_batch],
                         "advantages": None if self.data_dict["advantages"] is None else self.advantages[indices_batch],
                         "returns": None if self.data_dict["returns"] is None else self.returns[indices_batch]}
            
            yield minibatch
            
        
    def iterate_minibatches_undersampled(self, env: ParallelEnvironment, batch_size = 64):
        """Python iterator (with additional undersampling of majority class: detector experience) 
        used in order to loop over minibatches of sampled experience used for policy updates.

        @param env: Parallel environment corresponding to the sampled episodes.
        @param batch_size: Number of elements in each sampled minibatch, defaults to 64.
        
        @returns: Python generator (iterate_minibatches) yielding undersampled minibatches.
        """
        N = len(self.obs_indices)
        w = self._calculate_weights(env)
        p = self._apply_weights(env, w)

        sampler = WeightedRandomSampler(weights=p, num_samples=min(N, 1024), replacement=True)
        return self.iterate_minibatches(env, batch_size, sampler)        

    
    def _apply_weights(self, env: ParallelEnvironment, weights: Tuple[float, float, float]) -> torch.Tensor:
        w0, w1, w2 = weights
        nit = env.graph.next_is_tracker[self.obs_indices]
        it = env.graph.is_tracker[self.obs_indices]
        
        w_tensor = torch.ones_like(self.obs_indices).float()
        w_tensor[nit &  it] *= w0
        w_tensor[nit & ~it] *= w1
        w_tensor[~nit] *= w2
        return w_tensor
    
    def _calculate_weights(self, env: ParallelEnvironment) -> Tuple[float, float, float]:
        nit = env.graph.next_is_tracker[self.obs_indices]
        it = env.graph.is_tracker[self.obs_indices]

        num_1st = (nit & it).sum()
        num_2nd = (nit & ~it).sum()
        num_det = (~nit).sum()
        total = len(self.obs_indices)

        return ((total - num_1st)/total, 
                (total - num_2nd)/total, 
                (total - num_det)/total)
        

    @property
    def obs_indices(self) -> torch.Tensor:
        mask = self._create_property_mask(skip_first=True, skip_seed=True)
        return self.data_dict["indices"][~mask]
    
    @property
    def old_obs_indices(self) -> torch.Tensor:
        mask = self._create_property_mask(skip_first=True, skip_seed=True)
        old_indices = self.data_dict["indices"].clone()
        old_indices[:,:-1] = old_indices[:,1:].clone()
        return old_indices[~mask]
    
    @property
    def values(self) -> torch.Tensor:
        mask = self._create_property_mask(skip_first=True, skip_seed=True)
        return self.data_dict["values"][~mask]
    
    @property
    def hidden(self) -> torch.Tensor:
        mask = self._create_property_mask(skip_first=True, skip_seed=True)
        return self.data_dict["hidden"][~mask]
    
    @property
    def log_probs(self) -> torch.Tensor:
        mask = self._create_property_mask(skip_first=True, skip_seed=True)
        return self.data_dict["log_probs"][~mask]
    
    @property
    def act_indices(self) -> torch.Tensor:
        mask = self._create_property_mask(skip_first=True, skip_seed=True)
        return self.data_dict["actions"][~mask]
    
    @property
    def returns(self) -> torch.Tensor:
        mask = self._create_property_mask(skip_first=True, skip_seed=True)
        return self.data_dict["returns"][~mask]
    
    @property
    def advantages(self) -> torch.Tensor:
        mask = self._create_property_mask(skip_first=True, skip_seed=True)
        return self.data_dict["advantages"][~mask]
    
    
class MARLEpisodes(ParallelEpisodes):
    def __init__(self, evaluate: bool = False):
        super().__init__(full_rollout=True, evaluate=evaluate)

    def _create_coalition_mask(self):
        mask = (self.data_dict["actions"].T == -1) | self.data_dict["seed"].T
        return mask.all(dim=-1)
    
    def _get_transitions(self, indices: torch.Tensor) -> dict:
        transition = {"agent_mask": self.agent_mask[indices],
                      "obs": self.obs_indices[indices],
                      "old_obs": self.old_obs_indices[indices],
                      "log_probs": self.log_probs[indices], 
                      "act": self.act_indices[indices], 
                      "seed": self.seed[indices],
                      "done": self.done[indices],
                      "values":  None if self.data_dict["values"] is [] else self.values[indices],
                      "advantages": None if self.data_dict["advantages"] is None else self.advantages[indices],
                      "returns": None if self.data_dict["returns"] is None else self.returns[indices]}
            
        return transition
    
    def _get_resampled_indices(self, env: ParallelEnvironment, min_oversample_fac: int = 2, weights: torch.Tensor = None):
        unique_agent_indices = self.obs_indices.max(dim=-1)[0]
        it = env.graph.is_tracker[unique_agent_indices]
        nit = env.graph.next_is_tracker[unique_agent_indices]
        num_tracker_transitions = (it | nit).sum()

        indices = torch.arange(len(unique_agent_indices), device=it.device)
        probs = torch.ones_like(indices[~(it | nit)]).type(torch.float32) 
        if weights is not None and (weights[~(it | nit)] != 0).any():
            probs *= weights[~(it | nit)]
        selected_indices = torch.multinomial(probs, num_samples=min_oversample_fac * num_tracker_transitions,
                                            replacement=True)
        selected_indices = indices[~(it | nit)][selected_indices]

        indices = torch.cat([indices[(it | nit)].repeat(min_oversample_fac), selected_indices])
        return indices
    
    def iterate_transitions(self, env: ParallelEnvironment, indices: torch.Tensor = None) -> dict:
        if indices == None:
            unique_agent_indices = self.obs_indices.max(dim=-1)[0]
            indices = torch.arange(len(unique_agent_indices), device=unique_agent_indices.device)
        
        for index in indices:
            yield self._get_transitions(index)
            
    def iterate_transitions_resampled(self, env: ParallelEnvironment, min_oversample_fac: int = 2) -> dict:
        indices = self._get_resampled_indices(env, min_oversample_fac)
        return self.iterate_transitions(env, indices)
    
    def get_batch_resampled(self, env: ParallelEnvironment, min_oversample_fac: int = 2, 
                            weights: torch.Tensor = None) -> dict:
        indices = self._get_resampled_indices(env, min_oversample_fac, weights)
        return self._get_transitions(indices)
     
    @property
    def agent_mask(self) -> torch.Tensor:
        coal_mask = self._create_coalition_mask()
        agent_mask = (self.data_dict["actions"].T == -1) | self.data_dict["seed"].T
        return torch.flip(agent_mask[~coal_mask], dims=[0])[1:]
    
    @property
    def obs_indices(self) -> torch.Tensor:
        coal_mask = self._create_coalition_mask()
        indices = self.data_dict["indices"].T[~coal_mask]
        return torch.flip(indices, dims=[0])[1:]
    
    @property
    def old_obs_indices(self) -> torch.Tensor:
        coal_mask = self._create_coalition_mask()
        indices = self.data_dict["indices"].T[~coal_mask]
        return torch.flip(indices, dims=[0])[:-1]
    
    @property
    def log_probs(self) -> torch.Tensor:
        coal_mask = self._create_coalition_mask()
        log_probs = self.data_dict["log_probs"].T[~coal_mask]
        return torch.flip(log_probs, dims=[0])[1:]
    
    @property
    def seed(self) -> torch.Tensor:
        coal_mask = self._create_coalition_mask()
        seed = self.data_dict["seed"].T[~coal_mask]
        return torch.flip(seed, dims=[0])[1:]
    
    @property
    def done(self) -> torch.Tensor:
        coal_mask = self._create_coalition_mask()
        done = self.data_dict["done"].T[~coal_mask]
        return torch.flip(done, dims=[0])[1:]
    
    @property
    def act_indices(self) -> torch.Tensor:
        coal_mask = self._create_coalition_mask()
        actions = self.data_dict["actions"].T[~coal_mask]
        return torch.flip(actions, dims=[0])[1:]
    
    @property
    def returns(self) -> torch.Tensor:
        coal_mask = self._create_coalition_mask()
        returns = self.data_dict["returns"].T[~coal_mask]
        return torch.flip(returns, dims=[0])[1:]
    
    @property
    def advantages(self) -> torch.Tensor:
        coal_mask = self._create_coalition_mask()
        advantages = self.data_dict["advantages"].T[~coal_mask]
        return torch.flip(advantages, dims=[0])[1:]
    
    @property
    def values(self) -> torch.Tensor:
        coal_mask = self._create_coalition_mask()
        advantages = self.data_dict["values"].T[~coal_mask]
        return torch.flip(advantages, dims=[0])[1:]