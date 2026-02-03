import math
import torch
from torch import nn
from torch.autograd import Variable
from torch.nn import Parameter, init
from torch.nn import functional as F

from src.reinforcement.models.utils import masked_mean, masked_softmax


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim: int, permute: bool = False):
        """Scaled dot-product attention with additional softmax 
        activation (for scaling) as described in [Vaswani et al., 2017]

        @param dim_in: Dimensionality of the input features
        @param permute: Flip N-agents and N-actions dimensions -> switch between
                        action attention and agent attention.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.permute = permute
        
        self.mha = nn.MultiheadAttention(embed_dim, 1, batch_first=True, bias=True, add_bias_kv=False)
        
        self.layer_norm0 = nn.LayerNorm(embed_dim)
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.layer_norm2 = nn.LayerNorm(embed_dim)
        
        self.ff = nn.Sequential(nn.Linear(embed_dim, embed_dim, bias=True), nn.ReLU(),
                                nn.Linear(embed_dim, embed_dim, bias=True))

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """Forward pass of the scaled dot-product attention producing
        both attentive output [n_batch, n_actions, out_dim] and attention 
        weights [n_batch, out_dim, out_dim] by processing input x of shape
        [n_batch, n_actions, dim_in]

        @param x: Input tensor [n_batch, n_actions, dim_in].

        @returns: Scaled-dot product attention [n_batch, n_actions, out_dim] 
                 and corresponding attention weights [n_batch, n_actions, dim_in].
        """
        if mask is not None: 
            x[mask,:] = 0.0
            
        x = self.layer_norm0(x)
        
        if x.ndim == 4:
            if self.permute: x = x.permute([0, 1, -2, -1])
            x_flatten = x.flatten(0, 1)
            x_attn, _ = self.mha(x_flatten, x_flatten, x_flatten)
            x_attn = x_attn.view(*x.shape[:2], *x.shape[-2:])
            #attn_weights = attn_weights.view(*x.shape[:2], *attn_weights.shape[-2:])
            if self.permute: x_attn = x_attn.permute([0, 1, -2, -1])
        else: 
            if self.permute: x = x.permute([0, -2, -1])
            x_attn, _ = self.mha(x, x, x)
            if self.permute: x_attn = x_attn.permute([0, -2, -1])
        
        x_attn = self.layer_norm1(x_attn + x)  
        x_attn = self.layer_norm2(self.ff(x_attn) + x_attn)
        
        if mask is not None: 
            x_attn[mask,:] = 0.0

        return x_attn, None


class MaskedAdditiveAttention(nn.Module):
    def __init__(self, dim_in: int, noisy_linear: bool = False):
        """Additive attention mechanism [Bahdanau et al. 2015] used 
        as the final layer in the pointer network paper [Vinyals el al., 2015]
        extended by an masking mechanism for masked actions.

        @param input_size: Input feature size of the incoming data.
        """
        super().__init__()
        self.emb_size = dim_in
        self.linear_type = NoisyLinear if noisy_linear else nn.Linear
        self.V = self.linear_type(dim_in, 1, bias=True)
        self.W1 = self.linear_type(dim_in, dim_in, bias=True)
        self.W2 = self.linear_type(dim_in, dim_in, bias=True)


    def forward(self, e: torch.Tensor, d: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """Forward pass of the masked attention layer. Each attention 
        weight of the masked input is set to zero.

        @param d: First input to the attention mechanism. (in PointNet paper: decoder)
        @param e: Second input to the attention mechanism. (in PointNet paper: encoder)
        @param mask: Masked as defined by action tensor, defaults to None.
        
        @returns: Masked attention weights.
        """
        w1e: torch.Tensor = self.W1(e)
        w2d: torch.Tensor = self.W2(d)
        w2d = w2d.unsqueeze(-2) # [..., act_dim, feat_dim] (different for SA and MARL)
        
        tanh: torch.Tensor = torch.tanh(w1e + w2d)
    
        attn_weights: torch.Tensor = self.V(tanh)
        attn_weights = attn_weights.squeeze(dim=-1)
        
        if mask is not None:
            #attn_weights = torch.masked_fill(attn_weights, mask, 0.0)
            attn_weights[mask] = 0.0
            
        return attn_weights
    
    
class PE_ARF(nn.Module):
    def __init__(self, d_feat: int, d_out: int = None, scaling: int = 100):
        super().__init__()
        if d_out is None: d_out = d_feat
        self.s = scaling
        self.d_feat = d_feat
        self.d_out = d_out
        self.attn = MaskedAdditiveAttention(d_feat)
        self.W1 = nn.Linear(d_feat, d_feat)
        self.W2 = nn.Linear(d_feat, d_feat)
        self.fc = nn.Sequential(nn.Linear(d_feat, d_feat), nn.ReLU(),
                                nn.Linear(d_feat, 1), nn.Sigmoid())
        
        div_term = torch.exp(torch.arange(0, d_out, 2) * (-math.log(10000.0) / d_out))
        self.register_buffer('div_term', div_term)
    
    
    def forward(self, sim: torch.Tensor, ho: torch.Tensor, 
                ha: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Returns the positional encoding vector for an input feature x.

        @param x: Input feature x [Tensor]
        @return: Input feature x with positional encoding [Tensor]
        """
        w_i = masked_softmax(self.attn(ha, ho, mask), mask).unsqueeze(-1)
        c = (w_i * (self.W1(ha) + self.W2(ho.unsqueeze(-2)))).sum(dim=-2)
        q = torch.clip(self.fc(c), 1e-3, 1)
        sim = 1 - (sim + 1)/2
        sim = torch.clip(sim/q, 0, 1) * self.s
    
        repeat_dims = len(ho.shape[:-1])
        pe = torch.empty_like(ho[...,None,:self.d_out].repeat(*[1] * repeat_dims, sim.shape[-1], 1))
        pe[..., 0::2] = torch.sin(sim[...,None] * self.div_term) 
        pe[..., 1::2] = torch.cos(sim[...,None] * self.div_term) 
        
        return pe, q
    
    
class PE(nn.Module):
    def __init__(self, d_model: int, scaling: int = 100):
        super().__init__()
        self.s = scaling
        self.d_model = d_model
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        self.register_buffer('div_term', div_term)
    
    
    def forward(self, sim: torch.Tensor, ho: torch.Tensor, 
                ha: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Returns the positional encoding vector for an input feature x.

        @param x: Input feature x [Tensor]
        @return: Input feature x with positional encoding [Tensor]
        """
        sim = 1 - (sim + 1)/2 * self.s
        
        repeat_dims = len(ho.shape[:-1])
        pe = torch.empty_like(ho[...,None,:].repeat(*[1] * repeat_dims, sim.shape[-1], 1))
        pe[..., 0::2] = torch.sin(sim[:,:,None] * self.div_term) 
        pe[..., 1::2] = torch.cos(sim[:,:,None] * self.div_term) 
        
        return pe, None
            
        
class SummaryModule(nn.Module):
    def __init__(self, d_feat: int, d_out: int):
        super().__init__()
        self.d_feat = d_feat
        self.attn = MaskedAdditiveAttention(d_feat)
        self.W1 = nn.Linear(d_feat, d_out)
        self.W2 = nn.Linear(d_feat, d_out)
    
    def forward(self, ho: torch.Tensor,  ha: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Returns the positional encoding vector for an input feature x.

        @param x: Input feature x [Tensor]
        @return: Input feature x with positional encoding [Tensor]
        """
        w_i = masked_softmax(self.attn(ha, ho, mask), mask).unsqueeze(-1)
        return (w_i * (self.W1(ha) + self.W2(ho.unsqueeze(-2)))).sum(dim=-2)
    

class NoisyLinear(nn.Linear):
  def __init__(self, in_features, out_features, sigma_init=0.01, bias=True):
    super(NoisyLinear, self).__init__(in_features, out_features, bias=True)
    self.sigma_init = sigma_init
    self.sigma_weight = Parameter(torch.Tensor(out_features, in_features))  # σ^w
    self.sigma_bias   = Parameter(torch.Tensor(out_features))  # σ^b
    self.register_buffer('epsilon_weight', torch.zeros(out_features, in_features))
    self.register_buffer('epsilon_bias', torch.zeros(out_features))
    self.reset_parameters()

  def reset_parameters(self):
    if hasattr(self, 'sigma_weight'):  # Only init after all params added (otherwise super().__init__() fails)
      init.uniform_(self.weight, -math.sqrt(3 / self.in_features), math.sqrt(3 / self.in_features))
      init.uniform_(self.bias, -math.sqrt(3 / self.in_features), math.sqrt(3 / self.in_features))
      init.constant_(self.sigma_weight, self.sigma_init)
      init.constant_(self.sigma_bias, self.sigma_init)

  def forward(self, input):
    return F.linear(input, 
                    self.weight.to(input.device) + self.sigma_weight.to(input.device) * Variable(self.epsilon_weight.to(input.device)), 
                    self.bias.to(input.device) + self.sigma_bias.to(input.device) * Variable(self.epsilon_bias.to(input.device)))

  def sample_noise(self):
    self.epsilon_weight = torch.randn(self.out_features, self.in_features)
    self.epsilon_bias = torch.randn(self.out_features)

  def remove_noise(self):
    self.epsilon_weight = torch.zeros(self.out_features, self.in_features)
    self.epsilon_bias = torch.zeros(self.out_features)