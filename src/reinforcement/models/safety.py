from typing import Any, Tuple
from abc import ABC, abstractmethod

import torch
import numpy as np
from lapsolver import solve_dense

    
class SafetyPolicyLayerFunctionBase(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights: torch.Tensor, target_mask: torch.Tensor, lam: float, xi: float):
        ctx.lam = lam
        ctx.xi = xi
        ctx.weights = weights.detach().cpu().numpy()
        
        if target_mask != None:
            ctx.target_mask = target_mask.detach().cpu().numpy()
            ctx.weights[:,ctx.target_mask] = torch.inf
        
        
        indices = solve_dense(ctx.weights)
        
        #Masking for assigning no action for tracks without matching
        indices_mask = torch.ones_like(weights[:,0]).bool()
        indices_mask[indices[0]] = False
        
        ctx.matching_shape = (weights.shape[0], weights.shape[1] + 1)
        ctx.perfect_matchings = torch.zeros(ctx.matching_shape, device=weights.device) 
        
        ctx.perfect_matchings[indices] = 1.
        ctx.perfect_matchings[indices_mask, -1] = 1.

        return ctx.perfect_matchings

    
class BBSafetyPolicyLayerFunction(SafetyPolicyLayerFunctionBase):
    @staticmethod
    def forward(ctx, weights: torch.Tensor, target_mask: torch.Tensor, lam: float, xi: float):
        return super(BBSafetyPolicyLayerFunction, BBSafetyPolicyLayerFunction).forward(ctx, weights, target_mask, lam, xi)   

    @staticmethod
    def backward(ctx, grad_output):
        assert grad_output.shape == ctx.perfect_matchings.shape
 
        weights_prime = np.maximum(ctx.weights + ctx.lam * grad_output[:,:-1].cpu().numpy(), 0.0)
        
        if hasattr(ctx, "target_mask"):
            weights_prime[:,ctx.target_mask] = torch.inf
        
        indices = solve_dense(weights_prime)
        
        indices_mask = torch.ones_like(grad_output[:,0]).bool()
        indices_mask[indices[0]] = False
        
        better_matchings = torch.zeros(ctx.matching_shape, device=grad_output.device)
        better_matchings[indices] = 1.0
        
        gradient =  ctx.xi * ctx.perfect_matchings + (ctx.perfect_matchings - better_matchings)

        return gradient[:,:-1], None, None, None
    

class SafetyPolicyLayer:
    def __init__(self, lam: float, xi: float) -> None:
        self.safety_layer_fn = BBSafetyPolicyLayerFunction
        self.lam = lam
        self.xi = xi
        
    def __call__(self, weights: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        return self.safety_layer_fn.apply(weights, target_mask, self.lam, self.xi)