import torch
from torch import nn
from torch.nn import functional as F

from typing import Optional, Tuple

@torch.jit.script
def create_src_agg_indices(sim: torch.Tensor, mask: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    k = min(sim.shape[-1], k)
    
    if sim.ndim == 2:
        batch_offset = torch.arange(sim.shape[0]).repeat_interleave(k).to(sim.device)
        agg_index = batch_offset
    else:
        batch_offset = (torch.arange(sim.shape[1] * sim.shape[0]) * sim.shape[0]).repeat_interleave(k).to(sim.device)
        agg_index = (torch.arange(sim.shape[1] * sim.shape[0])).repeat_interleave(k).to(sim.device) 
    
    sim[mask] == 0
    src_index = torch.topk(sim, k=k, sorted=False, dim=-1)[1]
    src_index = src_index.flatten() + batch_offset

    return src_index, agg_index


def sample_gumbel_fn(x, eps=1e-20):
    U = torch.rand_like(x)
    return -torch.log(-torch.log(U + eps) + eps)


def masked_softmax(x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                   tau: float = 1.0, hard=False, sample_gumbel: bool = False,
                   dim: int = -1) -> torch.Tensor:
    
    if mask is None:
        return torch.softmax(x/tau, dim=-1)
    
    x_max  = torch.max(x, dim=dim, keepdim=True)[0] 
    x_exp  = torch.exp((x - x_max))
    x_exp  = (x_exp * (mask == False).float() / tau)#.to(x.device) # this step masks
    y_soft = (x_exp) / torch.sum((x_exp) + 1e-12, dim=dim, keepdim=True) # +1e-12 avoid nan for zero rows
    
    if hard:
        index = y_soft.max(dim, keepdim=True)[1]
        y_hard = torch.zeros_like(y_soft, memory_format=torch.legacy_contiguous_format).scatter_(dim, index, 1.0)

        return y_hard - y_soft.detach() + y_soft
    
    return y_soft


def masked_sigmoid(x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    x = torch.sigmoid(x)
    if mask != None:
        x = x  * (mask == False).float().to(x.device)
    
    return x


def masked_mean(x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """Masked version of the torch.mean functionality to ignore masked actions in 
    the final output of the mean operation (sum(non_masked)/#non_masked).

    @param x: Input tensor
    @param mask: Masking vector that defines padded actions, defaults to None

    @return: Masked mean of the input vector.
    """
    if mask is None:
        return torch.mean(x, dim=-1)
    
    x = torch.sum(x * (~mask).type_as(x), dim=-1)
    y = torch.sum((mask == False), dim=-1)
    return x / y


def masked_sum(x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """Masked version of the torch.sum functionality to ignore masked actions in 
    the final output of the sum operation.

    @param x: Input tensor
    @param mask: Masking vector that defines padded actions, defaults to None

    @return: Masked mean of the input vector.
    """
    if mask is None:
        return torch.sum(x, dim=-1)
    
    return  torch.sum(x * (~mask).type_as(x), dim=-1)


def create_embedding_modules(act_size: int, obs_size: int, emb_size: int):
   obs_embedding = nn.Sequential(nn.Linear(obs_size, emb_size), nn.ReLU(),
                                 nn.Linear(emb_size, emb_size))
   
   act_embedding = nn.Sequential(nn.Linear(act_size, emb_size), nn.ReLU(),
                                 nn.Linear(emb_size, emb_size)) 
   
   return obs_embedding, act_embedding