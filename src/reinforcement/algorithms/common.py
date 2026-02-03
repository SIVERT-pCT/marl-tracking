import torch

from src.reinforcement.environment import ParallelEnvironment
from src.reinforcement.episodes import ParallelEpisodes
from src.utils.phys import estim_track_log_prob

def calculate_rewards(env: ParallelEnvironment, episodes: ParallelEpisodes) -> torch.Tensor:
    rewards = torch.zeros_like(episodes.values_raw)
    
    for i, track in enumerate(episodes.trajectories):
        if len(track) <= 2:
            continue
        
        # skip first seeding step and fill  all
        # values in range -len(rew)-1:-1
        _, rew = estim_track_log_prob(env.graph, track)
        rewards[i, -len(rew)-1:-1] = rew
        
    return rewards


def calculate_returns(env: ParallelEnvironment, episodes: ParallelEpisodes, gamma: float = 0.99):
    mask = episodes._create_property_mask("returns", skip_first=True, skip_seed=True)
    
    rew_raw = calculate_rewards(env, episodes)    
    rew_norm = torch.zeros_like(rew_raw)
    
    nit = env.graph.next_is_tracker[episodes.obs_indices] 
    nit_expand = torch.zeros_like(mask).type(torch.bool)
    nit_expand[~mask] = nit #next layer is only defined for non-masked elements

    rew_raw_t = rew_raw[~mask & nit_expand]
    rew_raw_f = rew_raw[~mask & ~nit_expand]

    rew_norm[~mask & nit_expand] = (rew_raw_t - rew_raw_t.mean()) / (rew_raw_t.std() + 1e-10)                  
    rew_norm[~mask & ~nit_expand] =(rew_raw_f - rew_raw_f.mean()) / (rew_raw_f.std() + 1e-10)
    
    ret = torch.zeros_like(episodes.values_raw)

    # Buffer (single trajectory) [tPad,...,tPad, tT, tT-1,...,t1, t0]
    for i in range(rew_norm.shape[1]):
        ret[:,i] = ~mask[:,i] * (ret[:,i-1] + gamma * rew_norm[:,i])
       
    return ret, rew_raw


def explained_variance(episodes: ParallelEpisodes) -> torch.Tensor:
    assert episodes.returns.ndim == 1 and episodes.values.ndim == 1
    var_y = torch.var(episodes.returns)
    return torch.nan if var_y == 0 else 1 - torch.var(episodes.returns - episodes.values) / var_y