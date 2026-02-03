import torch
from torch.nn import functional as F

from src.utils.phys import estim_track_log_prob, calculate_scattering_angles
from src.reinforcement.environment import ParallelEnvironment
from src.reinforcement.episodes import ParallelEpisodes


def calculate_scattering_rewards(env: ParallelEnvironment, episodes: ParallelEpisodes) -> torch.Tensor:
    rewards = torch.zeros_like(episodes.values_raw)
    masks = episodes._create_property_mask(skip_first=True, skip_seed=True)

    for i, (track, mask) in enumerate(zip(episodes.trajectories, masks)): 
        _, rew = estim_track_log_prob(env.graph, track)
        rewards[i, ~mask] = rew.float()
        
    return rewards


def calculate_deflection_rewards(env: ParallelEnvironment, episodes: ParallelEpisodes) -> torch.Tensor:
    rewards = torch.zeros_like(episodes.values_raw)
    masks = episodes._create_property_mask(skip_first=True, skip_seed=True)

    for i, (track, mask) in enumerate(zip(episodes.trajectories, masks)): 
        _, rew = calculate_scattering_angles(env.graph, track)
        rewards[i, ~mask] = -rew.float()
        
    return rewards


def calculate_single_step_deflection_rewards(o_pos: torch.Tensor, c_pos: torch.Tensor, a_pos: torch.Tensor):
    x0_x1 = o_pos - c_pos; x1_x2 = c_pos - a_pos
    return - torch.nan_to_num(torch.acos(F.cosine_similarity(x1_x2, x0_x1, dim=-1)))