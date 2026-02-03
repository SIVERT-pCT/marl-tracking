import torch
import numpy as np
from abc import ABC

from src.utils.graph import TGraph, get_act_features, norm, query_neighborhood


def sample_pairwise_confusions(N: int, k: int, allowed_from, weight_matrix, cost_matrix = None, top_n: int = 8):
    allowed_from = list(allowed_from)
    np.random.shuffle(allowed_from)
    used_from = set()
    used_to = set()
    selected_pairs = []
    current_k = 0
    if k ==0:
        return ()
    
    for f in allowed_from:
        if f in used_to:
            continue  # skip if this "from" was already used as a "to"
        possible_to = [t for t in range(N) if t != f and t not in used_to and t not in used_from]
        if not possible_to:
            continue
        weights = np.array([weight_matrix[f, t] for t in possible_to], dtype=np.float64)
        if weights.sum() == 0:
            continue

        top_indices = np.argsort(weights)[-top_n:]
        top_candidates = [possible_to[i] for i in top_indices]
        top_weights = weights[top_indices]
        top_weights = top_weights / top_weights.sum()
        t = np.random.choice(top_candidates, p=top_weights)

        feasible_cost = True if cost_matrix == None else current_k + cost_matrix[f, t] <= k +1 
        if not feasible_cost:
            continue
        
        if cost_matrix != None:
            current_k += cost_matrix[f, t]
            
        selected_pairs.append((f, t))
        used_from.add(f)
        used_to.add(t)

        if cost_matrix != None and current_k >= k:
            break
        elif cost_matrix == None and len(selected_pairs) == k:
            break

    return selected_pairs


def corrupt_actions(act, pairs):
    fwd_pair_dict = dict(pairs)
    bwd_pair_dict = {v: k for k, v in pairs}

    c_act = act.clone()

    for i in range(len(act)):
        if act[i].item() in fwd_pair_dict:
            c_act[i] = fwd_pair_dict[act[i].item()]
        elif act[i] in bwd_pair_dict:
            c_act[i] = bwd_pair_dict[act[i].item()]
        else:
            c_act[i] = act[i]

    return c_act


class TrackSeedingBase(ABC):
    def __init__(self, graph: TGraph, k: int) -> None:
        super().__init__()
        self._graph = graph
        self._k = k
        
    def get_actions(self, obs: torch.Tensor, seed: torch.BoolTensor, 
                    occupied: torch.Tensor = None, done: torch.Tensor = None) -> torch.Tensor:
        pass
    
    @property
    def k(self) -> int:
        return self._k
    
    @property
    def graph(self) -> TGraph:
        return self._graph
    

class GroundTruthSeeding(TrackSeedingBase):
    def __init__(self, graph: TGraph) -> None:
        """Initial track seeding algorithm using the ground 
        truth in order to determine the next action for an 
        observation (1 observation -> 1 action).

        @param env: Environment describing the dynamics of the system
        """
        super().__init__(graph, k=1)
           
    def get_actions(self, obs: torch.Tensor, seed: torch.BoolTensor, 
                    occupied: torch.Tensor = None, done: torch.Tensor = None) -> torch.Tensor:
        """Returns the corresponding actions for a set of observations 
        according to the eventID of the track.

        @param obs: Tensor containing multiple observations.
        @param seed: Masking tensor which is true for all observations 
                     that should be used for track seeding.
        @occupied: Not used.
        @done: Not used.

        @returns: Corresponding actions for obs[seed].
        """
        obs = obs[seed]
        neighborhoods = query_neighborhood(self.graph, obs, to_list=False)
        matches = self.graph.y[neighborhoods] == self.graph.y[obs][:,None]
        matches[neighborhoods == -1] = False
        act = torch.argmax(matches.type(torch.long), dim=-1)
        act[matches.sum(dim=-1) == 0] = -1
        return act


class CorruptedGroundTruthSeeding(TrackSeedingBase):
    def __init__(self, graph: TGraph, p: float) -> None:
        """ Custom track seeding algorithm which uses the ground truth actions
        but corrupts them with probability p by swapping them with other actions.
        
        @param graph: Graph describing the dynamics of the system
        @param p: Probability of corrupting a ground truth action.
        """
        super().__init__(graph, 1)
        assert 0.0 <= p < 1.0, "p must be in [0, 1)"
        self.p = p

    def get_actions(self, obs: torch.Tensor, seed: torch.BoolTensor, 
                    occupied: torch.Tensor = None, done: torch.Tensor = None) -> torch.Tensor:
        """Returns the corresponding actions for a set of observations 
        according to the eventID of the track, with probability p corrupted.
        
        @param obs: Tensor containing multiple observations.
        @param seed: Masking tensor which is true for all observations 
                     that should be used for track seeding. 
        @occupied: Not used.
        @done: Not used.
        
        @returns: Corresponding (possibly corrupted) actions for
        """
        obs = obs[seed]
        neighborhoods = query_neighborhood(self.graph, obs, to_list=False)
        matches = self.graph.y[neighborhoods] == self.graph.y[obs][:,None]
        matches[neighborhoods == -1] = False
        act = torch.argmax(matches.type(torch.long), dim=-1)
        act[matches.sum(dim=-1) == 0] = -1

        k = (torch.rand(act.shape) <= self.p).squeeze().sum()
        allowed_from = act.tolist()
        dist_matrix = torch.cdist(self.graph.pos[neighborhoods[0]], 
                                  self.graph.pos[neighborhoods[0]], p=2.0)
        
        cost_matrix = torch.zeros_like(dist_matrix)
        cost_matrix[act,:] += 1
        cost_matrix[:,act] += 1
        c = cost_matrix

        w = torch.exp(-dist_matrix).cpu().numpy()
        pairs = sample_pairwise_confusions(dist_matrix.shape[0], k, allowed_from, w, c, top_n=8)

        return corrupt_actions(act, pairs)