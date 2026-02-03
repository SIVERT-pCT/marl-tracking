from typing import Generator, List, Tuple, Union, Optional
import numpy as np
import os
import torch
import warnings
from torch import nn
from torch.distributions import Categorical, Distribution
from torch.nn import functional as F

from src.reinforcement.environment import ParallelEnvironment
from src.reinforcement.episodes import MARLEpisodes, ParallelEpisodes
from src.reinforcement.models.actor_critic import (ActorCriticBase, MixingNetworkBase, has_continuous_actions, has_cost_value, 
                                                   has_stochastic_policy, is_multi_agent, has_factored_value_function, is_state_action_value_function)
from src.utils.graph import get_act_features, get_obs_features
from src.reinforcement.models.safety import SafetyPolicyLayer
from src.utils.seeding import (GroundTruthSeeding, CorruptedGroundTruthSeeding, TrackSeedingBase)


global_counter = 0
particle_density = 0
save_cost_matrices = False
cost_matrix_dir = "cost_matrices"

def requires_seeding(seed: torch.Tensor) -> bool:
    return seed.any()

def requires_policy_eval(seed: torch.Tensor, network_mask: torch.Tensor): 
    return (~seed).any() and network_mask.any()

def has_no_train_info(seed, done) -> bool:
    return torch.all(seed | done)

def one_hot_with_invalid(x, num_classes: int) -> torch.Tensor:
    x = x.clone() #Do not change action of reference tensor
    x[x == -1] = num_classes - 1
    return F.one_hot(x, num_classes)

def evaluate_policy(actor_critic: nn.Module, obs_feat: torch.Tensor, 
                    act_feat: torch.Tensor, sim: torch.Tensor, act_mask: torch.Tensor, 
                    hidden: Optional[torch.Tensor] = None) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], 
                                                                         torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Evaluate the given actor_critic network for an given input and calculate policy
    probabilities and values.

    Parameters
    ----------
    actor_critic : Union[nn.Module, Tuple[nn.Module, nn.Module]]
        Actor critic network. (Either joint model architecture or two models of type nn.Module)
    obs_feat : torch.Tensor
        Current observation feature batch.
    act_feat : torch.Tensor
        Current action feature batch.
    sim : torch.Tensor
        Cosine similarities between current track hit and next track candidates.
    act_mask : torch.Tensor
        Masking vector of shape [n_batch, max_actions] where each value of 
        batch dim is set to true if it doesn't contain an actual action and 
        is only padded to match the tensor dim.
    hidden : torch.Tensor
        Optional hidden state representation for POMDP, by default None

    Returns
    -------
    Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, torch.Tensor]
        Evaluated policy output containing policy representation, reward- and values 
        and optional hidden state representation.
    """
    if isinstance(actor_critic, ActorCriticBase):
        policy, values, obs_emb, act_emb = actor_critic(obs_feat, act_feat, sim, act_mask, None)
    elif has_factored_value_function(actor_critic):
        policy, values, obs_emb, act_emb = actor_critic[0](obs_feat, act_feat, sim, act_mask, None)
    else:
        raise TypeError("Invalid configuration of actor critic")
    
    return policy, values, obs_emb, act_emb


def evaluate_policy_marl(actor_critic: ActorCriticBase, obs_feat: torch.Tensor, act_feat: torch.Tensor, 
                         sim: torch.Tensor, act_mask: torch.Tensor, agent_mask: Optional[torch.Tensor] = None, 
                         hidden: Optional[torch.Tensor] = None) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], 
                                                                         torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """ Evaluate the given MARL actor_critic network for an given input and calculate policy probabilities and values.

    Parameters
    ----------
    actor_critic : Union[nn.Module, Tuple[nn.Module, nn.Module]]
        Actor critic network. (Either joint model architecture or two models of type nn.Module)
    obs_feat : torch.Tensor
        Current observation feature batch.
    act_feat : torch.Tensor
        Current action feature batch.
    sim : torch.Tensor
        Distances between current track hit and next track candidates
    act_mask : torch.Tensor
        Masking vector of shape [n_batch, max_actions] where each value of 
        batch dim is set to true if it doesn't contain an actual action and 
        is only padded to match the tensor dim.
    agent_mask : torch.Tensor, optional
        _description_, by default None
    hidden : torch.Tensor, optional
        Optional hidden state representation for POMDP, by default None

    Returns
    -------
    Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, torch.Tensor]
        Evaluated policy output containing policy representation, reward- and values 
        and optional hidden state representation.
    """
    if isinstance(actor_critic, ActorCriticBase):
        policy, values, obs_emb, act_emb = actor_critic(obs_feat, act_feat, sim, act_mask, hidden)
    elif has_factored_value_function(actor_critic):
        policy, values, obs_emb, act_emb = actor_critic[0](obs_feat, act_feat, sim, act_mask, None, hidden)
    else:
        raise TypeError("Invalid configuration of actor critic")
    
    return policy, values, obs_emb, act_emb


def get_distribution_from_policy(policy: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                                 seed_act_mask: Optional[torch.Tensor] = None,
                                 agent_mask: Optional[torch.Tensor] = None,
                                 safety_layer: Optional[SafetyPolicyLayer] = None,
                                 pad_invalid_action: bool = True) -> Distribution:
    """Returns a torch.distributions.Distribution representation (either Categorical or Multivariate Normal)
    given a evaluated policy output of a parametrized policy representation. If agent mask and safety layer are not None
    the resulting distribution is (N-M x n_actions), where N = total number of items in padded policy and M = number 
    of elements masked by agent mask.

    Parameters
    ----------
    policy : Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        Policy output of a parametrized policy representation either probs for discrete actions
        or tuple (mu, sigma) for continuous actions.

    Returns
    -------
    Distribution
        Distribution representation of policy output.
    """
    if safety_layer != None and not isinstance(safety_layer, SafetyPolicyLayer):
            raise Exception("Safety layer must be differentiable.")
        
    if safety_layer != None:
        # Target probability vector (one hot encoding of the actions), where all 
        # Actions used for seeding are marked with a torch.inf -> No valid selection
        def get_single_safe_policy(p: torch.Tensor, sam: torch.Tensor) -> torch.Tensor:
            target_probs = torch.eye(sam.shape[-1]).to(sam.device)
            M = torch.norm(p[:,None,:] - target_probs[None,:,:], dim=-1)
            return safety_layer(M, sam)

        
        if policy.ndim == 2:
            policy = get_single_safe_policy(policy, seed_act_mask)
        else:
            assert agent_mask != None, "Invalid combination of padded policy batch and no agent mask."
            policy = torch.concat([get_single_safe_policy(p[~am], sam) for p, am, sam in \
                zip(policy, agent_mask, seed_act_mask)], dim=0)
            
            assert policy.shape[0] == (~agent_mask).sum()
    else:
        policy = policy[~agent_mask] if agent_mask != None else policy
        if pad_invalid_action:
            policy = F.pad(input=policy, pad=(0,  1), mode='constant', value=0)

    dist = Categorical(policy)
        
    return dist


def get_actions_from_stochastic_policy(policy: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], 
                            seed_act_mask: torch.Tensor, stochastic: bool,
                            safety_layer: torch.autograd.Function = None) -> Tuple[torch.Tensor, Optional[torch.Tensor], 
                                                                            torch.Tensor, torch.Tensor]:
    """ Evaluates an action given a defined categorical distribution
    defined by the underlying policy (pi) based on the specified 
    strategy (random, best action)

    Parameters
    ----------
    policy : Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        Policy output of a parametrized policy representation either probs for discrete actions
        or tuple (mu, sigma) for continuous actions.
    stochastic : bool
        Determines whether the policy should be evaluated as a stochastic policy (random)
    positions: Tuple[torch.Tensor, torch.Tensor]:
        Tuple containing position of current observations and next possible actions.

    Returns
    -------
    Tuple[torch.Tensor, Distribution]
        Selected actions and policy distribution representation
    """
    dist = get_distribution_from_policy(policy, seed_act_mask, None, safety_layer)
    act = dist.sample() if stochastic and safety_layer == None else torch.argmax(dist.probs, dim=1) 
    return act, dist.log_prob(act), dist.entropy() 
        
    
    
def get_actions_from_deterministic_policy(policy: torch.Tensor, seed_act_mask: torch.Tensor, 
                                          safety_layer: Optional[SafetyPolicyLayer] = None, 
                                          action_noise: Optional[Distribution] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    if action_noise:
        policy = action_noise.sample(policy)
        
    # Target probability vector (one hot encoding of the actions), where all 
    # Actions used for seeding are marked with a torch.inf -> No valid selection
    target_probs = torch.eye(seed_act_mask.shape[-1]).to(seed_act_mask.device)
    policy_probs = policy
    
    if safety_layer:
        #M = 1 - policy
        M = torch.norm(policy_probs[:,None,:] - target_probs[None,:,:], dim=-1)
        policy = safety_layer(M, seed_act_mask)

        global save_cost_matrices

        if save_cost_matrices:
            global global_counter
            global particle_density 
            global cost_matrix_dir
            file_path = os.path.join(cost_matrix_dir, f"cost_matrix_p_{particle_density}_{global_counter}.npy")
            os.makedirs(cost_matrix_dir, exist_ok=True)
            np.save(file_path, M.detach().cpu().numpy())
            global_counter += 1
    
    actions = torch.argmax(policy, dim=-1)
    
    # Map no matching action (max_actions + 1) to finish
    # episodes action -1 defined in env implementation.
    if safety_layer is not None:
        actions[actions == (policy.shape[-1] - 1)] = -1
    
    return actions
                         

def evaluate_actions_for_stochastic_policy(policy: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], 
                                           transition_data: dict, act_mask: Optional[torch.Tensor] = None,
                                           safety_layer: Optional[SafetyPolicyLayer] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate n-transitions or a transition  of sampled trajectories (single-agent or multi-agent) 
    given an stochastic policy output determining log_probs and entropies of the individual actions, specified
    by the transition data.

    Parameters
    ----------
    policy : torch.Tensor
        _description_
    transition_data : dict
        Dictionary containing sampled experience.

    Returns
    -------
    _type_
        _description_
    """
    act = transition_data["act"]
    agent_mask = transition_data.get("agent_mask")
    
    if agent_mask != None:
        act = act[~agent_mask]
            
    seed_act_mask = None

    if safety_layer != None:
        batch_indices, _ = torch.where(transition_data["seed"])
        action_indices = transition_data["act"][transition_data["seed"]]

        seed_act_mask = torch.zeros_like(act_mask)

        # [batch dim, agent dim, action dim]
        seed_act_mask[batch_indices,:,action_indices] = torch.ones_like(seed_act_mask[batch_indices,:,action_indices]).bool()

        # Remove action dim and combine it with action mask 
        # -> masked actions are also invalid
        seed_act_mask = (seed_act_mask[:,0] | act_mask[:,0]) 
    
    if safety_layer != None:
        dist = get_distribution_from_policy(policy, seed_act_mask, agent_mask, safety_layer)
    else:
        #Single batch operation without for loop in get_distribution from policy
        policy = policy if agent_mask == None else policy[~agent_mask]  
        dist = get_distribution_from_policy(policy, seed_act_mask, None, safety_layer)
        
    log_probs = dist.log_prob(act)
    entropy = dist.entropy()
    
    if agent_mask != None: 
        log_probs_ext = torch.zeros_like(transition_data["values"])
        entropy_ext = torch.zeros_like(transition_data["values"])
        log_probs_ext[~agent_mask] = log_probs
        entropy_ext[~agent_mask] = entropy
        return log_probs_ext, entropy_ext
        
    return log_probs, entropy


def evaluate_actions(env: ParallelEnvironment, transition_data: dict, actor_critic: ActorCriticBase,  
                     embedding_net: Optional[nn.Module] = None, embedding_type: str = 'act', 
                     safety_layer: Optional[torch.autograd.Function] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate n-transitions or a transition  of sampled trajectories (single-agent or multi-agent) 
    determining the values, log_probs and entropies of the individual actions.

    Parameters
    ----------
    env : ParallelEnvironment
        Parallel environment determining the transition dynamics of the system
    transition_data : dict
        Dictionary containing sampled experience.
    actor_critic : PolicyBase
        Actor critic architecture either shared or as tuple (actor, critic).
    embedding_net : nn.Module, optional
        Graph neural network used for node embedding., by default None
    embedding_type : str, optional
        Type of the embedding (either 'obs', 'act', 'both or 'none')., by default 'act'

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        Tuple of values, log_probs and entropies.
    """
    if not has_stochastic_policy(actor_critic):
        raise Exception("Evaluate actions is only a valid function call for stochastic policies!")
    
    max_actions = int(env.graph.edges_per_node.max())

    agent_mask = transition_data.get("agent_mask") #None if key doesn't exists
    obs_emb, act_emb = get_embeddings(env, embedding_net, embedding_type)
    old_obs, obs = (transition_data["old_obs"], transition_data["obs"])

    old_obs_pos = env.graph.pos[old_obs]
    obs_feat, obs_pos = get_obs_features(env.graph, old_obs, obs, obs_emb, agent_mask)
    act_feat, act_pos, act_mask = get_act_features(env.graph, obs, max_actions, act_emb, agent_mask)

    hid = transition_data["hidden"] if hasattr(actor_critic, "pomdp") and actor_critic.pomdp else None
    sim = get_cosine_similarity(old_obs_pos, obs_pos, act_pos)

    default_args = [actor_critic, obs_feat, act_feat, sim, act_mask] 
    policy, values, obs_emb_, act_emb_ = evaluate_policy_marl(*default_args, agent_mask, hid) \
                                    if is_multi_agent(actor_critic) \
                                    else evaluate_policy(*default_args, hid)


    if has_factored_value_function(actor_critic):
        values = actor_critic[-1](obs_emb_, act_emb_, act_mask, None, agent_mask)
    
    log_prob, entropy = evaluate_actions_for_stochastic_policy(policy, transition_data, act_mask, safety_layer)

    return values, log_prob, entropy


def get_embeddings(env: ParallelEnvironment, embedding_net: nn.Module, 
                   embedding_type: str) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Get node embeddings of a graph representation given a particular embedding type.

    Parameters
    ----------
    env : ParallelEnvironment
        Parallel environment determining the transition dynamics of the system
    embedding_net : nn.Module
        Graph neural network used for node embedding
    embedding_type : str
        Type of the embedding (either 'obs', 'act', 'both or 'none')

    Returns
    -------
    Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]
        Tuple containing specific embeddings (either embeddings or None for 
        observation and action embedding)
    """
    with torch.no_grad():
        if embedding_net is None:
            return None, None
        
        embeddings = embedding_net(env.graph.x, env.graph.edge_index, env.graph.edge_attr)
        obs_emb = embeddings if embedding_type in ['both', 'obs'] else None
        act_emb = embeddings if embedding_type in ['both', 'act'] else None
    
    return obs_emb, act_emb


def expand_seeding_mask(seed: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Expand the seeding mask (one element per observation) to match the 
    total number of elements after seeding with k seeds per observation.
    repeats = (1 if no seeding required, k otherwise)

    Parameters
    ----------
    seed : torch.Tensor
        Seeding mask for observations as defined by environment.
    k : int
        Number of initial seeds per observation.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        Tensor containing repeats per observation and expanded seeding mask.
    """
    repeats = seed.type(torch.long) * k + (~seed).type(torch.long)
    return repeats, seed.repeat_interleave(repeats)


def get_cosine_similarity(last: torch.Tensor, current: torch.Tensor, next: torch.Tensor) -> torch.Tensor:
    """Calculates cosine similarity between possible track segments (last -> current, 
    current -> next) used for similarity encoding.

    Parameters
    ----------
    last : torch.Tensor
        Position of previously reconstructed [batch, (optional: agents), 3].
    current : torch.Tensor
        Position of current reconstructed [batch, (optional: agents), 3].
    next : torch.Tensor
        Positions of next hit candidates [batch, (optional: agents), n_hits, 3].

    Returns
    -------
    torch.Tensor
        Cosine similarities.
    """
    x0_x1 = current[...,None,:] - last[...,None,:]
    x1_x2 = next - current[...,None,:]

    return F.cosine_similarity(x0_x1, x1_x2, dim=-1)


def expand_mask_for_k_seeds(seed_expand: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Returns new expanded mask, where elements for new tracks (k-seeds) are 
    expanded in new masking tensor.

    Parameters
    ----------
    seed_expand : torch.Tensor
        Expand definition for mask (how many repeats for each seeding element)
    mask : torch.Tensor
        Masking tensor.

    Returns
    -------
    torch.Tensor
        Expanded masking tensor.
    """
    exp_mask = torch.zeros_like(seed_expand).type(torch.bool)
    exp_mask[~seed_expand] = mask
    return exp_mask


def configure_sampling(train_mode: bool, actor_critic: nn.Module, embedding_net: nn.Module) -> None:
    """Enables/disables eval mode of network architecture based on evaluate variable

    Parameters
    ----------
    train_mode : bool
        Determines which mode (eval/train) should be enabled. 
    actor_critic : nn.Module
        Actor-critic network architecture.
    embedding_net : nn.Module
        Embedding network architecture.
    """
    #if train_mode:  
    #    actor_critic.train()
    #    embedding_net.train()
    #else:
    #    actor_critic.eval()
    #    embedding_net.eval()


def stepwise_sample_trajectories(env: ParallelEnvironment, actor_critic: ActorCriticBase, embedding_net: nn.Module,  
        embedding_type: str = 'act', stochastic: bool=True, full_rollout: bool = False, 
        evaluate: bool = False, no_grad: bool = True, max_tracks: int = None, 
        yield_last: bool = False, max_actions: int = None, safety_layer: SafetyPolicyLayer = None,
        action_noise: Distribution = None, select_true_actions: bool = False, save_true_actions: bool = False,
        seeding_fn = lambda graph: GroundTruthSeeding(graph)) -> Generator:

    #assert not actor_critic.pomdp, "Support for POMDP removed!"
    #configure_sampling(train_mode, actor_critic, embedding_net)
    
    max_actions =  max_actions if max_actions is not None else int(env.graph.edges_per_node.max())
    max_nodes   = int(env.graph.num_nodes_layerwise.max())
    
    seeding = seeding_fn(env.graph)
    
    old_obs, old_obs_pos = None, torch.zeros_like(env.graph.pos[0]).unsqueeze(0)
    
    obs, seed, done  = env.reset(full_rollout, max_tracks=max_tracks) # sample random if not eval mode
    obs_emb, act_emb = get_embeddings(env, embedding_net, embedding_type)

    while not all(done):
        with torch.set_grad_enabled(not no_grad):
            obs_feat, obs_pos = get_obs_features(env.graph, old_obs, obs[~seed], obs_emb)
            act_feat, act_pos, act_mask = get_act_features(env.graph, obs[~seed], max_actions, act_emb)
            
            # Mask input (mask == False) if track is finished or requires seeding!
            network_mask = torch.logical_and(torch.sum(act_mask, dim=1) < max_actions, ~done[~seed])
            similarities = get_cosine_similarity(old_obs_pos, obs_pos, act_pos)
            repeats, seed_expand = expand_seeding_mask(seed, seeding.k)
            
            # Combined masking (only update values covered by policy) -> removes
            # seeding and finished tracks
            exp_network_mask = expand_mask_for_k_seeds(seed_expand, network_mask) 
            done_expand = expand_mask_for_k_seeds(seed_expand, done[~seed])
            comb_mask = torch.logical_and(~seed_expand, exp_network_mask)

            #Do not update values if evaluation mode -> improvement in memory consumption and speed
            if not evaluate:
                # Should be used either for state values V(s) -> (e.g. PPO) or state-action values Q(s,a) -> (e.g. MADDPG)
                # state value function and state-action function require different parametrization.
                values = torch.zeros_like(seed_expand, dtype=torch.float) 
                    
                if has_stochastic_policy(actor_critic):
                    log_probs = torch.zeros_like(seed_expand, dtype=torch.float)
                    entropy   = torch.zeros_like(seed_expand, dtype=torch.float)
                else:
                    log_probs = entropy = None
            else: 
                log_probs = values = entropy = None
            
            actions = torch.empty_like(seed_expand, dtype=torch.long).fill_(-1) 
            
            if requires_seeding(seed):
                if env.current_step == 0:
                    act_policy = None

                act_seeding = seeding.get_actions(obs, seed, act_policy, done)
                actions[seed_expand] = act_seeding
            
            # Skip policy evaluation if all tracks require seeding.
            if requires_policy_eval(seed, network_mask):
                default_args = [actor_critic, obs_feat[network_mask], act_feat[network_mask], 
                                similarities[network_mask], act_mask[network_mask]] 
                
                
                policy, rval, obs_emb_, act_emb_ = evaluate_policy_marl(*default_args, None, None)\
                                                            if is_multi_agent(actor_critic)\
                                                            else evaluate_policy(*default_args, None)
                
                                                                
                act_pos_inf = act_pos.clone()
                act_pos_inf[act_mask] = torch.inf
                if requires_seeding(seed): 
                    # allows to assign to seeded actions for soft assignment.
                    act_seed_mask = torch.zeros_like(act_mask)
                    act_seed_mask[:,act_seeding] = True
                    act_pos_inf[act_seed_mask] = torch.inf
                else:
                    act_seed_mask = torch.zeros_like(act_mask)
                
                # Equals for all active agents -> [0]                            
                act_seed_mask = act_seed_mask[0] | act_mask[network_mask][0]
                
                if has_stochastic_policy(actor_critic):
                    (act_policy, act_log_probs, 
                     act_entropy) = get_actions_from_stochastic_policy(
                                        policy, act_seed_mask, stochastic,
                                        safety_layer=safety_layer)
                    
                    if not evaluate:
                        log_probs[comb_mask] = act_log_probs
                        entropy[comb_mask] = act_entropy
                else:
                    
                    act_policy = get_actions_from_deterministic_policy(
                                    policy, act_seed_mask,
                                    safety_layer=safety_layer,
                                    action_noise=action_noise)
                    
                    entropy = Categorical(policy).entropy()
                    
                if has_factored_value_function(actor_critic):
                    if not evaluate:
                        if is_state_action_value_function(actor_critic[1]):
                            a_one_hot = one_hot_with_invalid(act_policy, max_actions + 1).float()
                            rval = actor_critic[-1](obs_emb_, act_emb_, act_mask[network_mask], a_one_hot, None)
                        else:
                            rval = actor_critic[-1](obs_emb_, act_emb_, act_mask[network_mask], None, None)
                    else: 
                        rval = None
                
                
                if not evaluate:
                    values[comb_mask] = rval
                
                actions[comb_mask] = act_policy
                
                pos_aggr = (old_obs_pos[network_mask], obs_pos[network_mask], 
                            act_pos[network_mask][0][actions[exp_network_mask]]) 
                
            # Repeat observations for seeded tracks (k-times)
            old_obs = obs.repeat_interleave(repeats)
            old_obs_pos = env.graph.pos[old_obs]

            current_layer = env.graph.num_layers - env.current_step 
            add_missing = (full_rollout and current_layer > 4)

            env_actions = actions if not select_true_actions else env.get_true_action_for_current_state()
            actions = actions if not save_true_actions else env.get_true_action_for_current_state()
            obs, seed, done = env.step(env_actions, seeding.k, add_missing)
        
        yield {
            "obs_feat": None  if has_no_train_info(seed_expand, done_expand) else obs_feat[network_mask], 
            "act_feat": None  if has_no_train_info(seed_expand, done_expand) else act_feat[network_mask],
            "sim": None if has_no_train_info(seed_expand, done_expand) else similarities[network_mask],
            "act_mask": None  if has_no_train_info(seed_expand, done_expand) else act_mask[network_mask],
            "hidden": None,
            "act_seed_mask": None if has_no_train_info(seed_expand, done_expand) else act_seed_mask,
            "o_pos": None if has_no_train_info(seed_expand, done_expand) else pos_aggr[0],
            "c_pos": None if has_no_train_info(seed_expand, done_expand) else pos_aggr[1],
            "a_pos": None if has_no_train_info(seed_expand, done_expand) else pos_aggr[2],
            "obs": old_obs,
            "act": actions,
            "log_probs": log_probs,
            "entropy": entropy,
            "values": values,
            "done": done_expand,
            "seed": seed_expand
        }

    if yield_last:
         yield {
            "obs_feat": None,
            "act_feat": None,
            "sim": None,
            "act_mask": None,
            "hidden": None,
            "act_seed_mask": None,
            "o_pos": None,
            "c_pos": None,
            "a_pos": None,
            "obs": obs,
            "act": None,
            "log_probs": None,
            "entropy": None,
            "values": None,
            "done": done,
            "seed": None
        }


def sample_trajectories(env: ParallelEnvironment, actor_critic: ActorCriticBase, embedding_net: nn.Module,  
    embedding_type: str = 'act', stochastic: bool=True, full_rollout: bool = False, 
    evaluate: bool = False, no_grad: bool = True, max_tracks: int = None,
    safety_layer: SafetyPolicyLayer = None, select_true_actions: bool = False,
    save_true_actions: bool = False, seeding_fn = lambda graph: GroundTruthSeeding(graph)) -> Union[ParallelEpisodes, MARLEpisodes]:
    """Sample multiple parallel trajectory rollouts (track candidates) using the current
    stochastic policy for determining the transition probabilities for each time step.

    Parameters
    ----------
    env : ParallelEnvironment
        Parallel environment determining the transition dynamics of the system.
    actor_critic : PolicyBase
        Torch actor critic model architecture.
    embedding_net : nn.Module
        Architecture for generating gnn embeddings for every node in the graph.
    embedding_type : str, optional
        Type of the embedding (either 'obs' or 'act' or 'both), defaults to 'both'., by default 'act'
    stochastic : bool, optional
        Determines whether the selection of an action should be stochastic based 
        on the probabilities determined by the policy pi, by default True
    evaluate : bool, optional
        Enable evaluation mode of the environment. All initial nodes are selected 
        for sampling parallel trajectories, by default False
    no_grad : bool, optional
        Disable gradient calculation for trajectories, defaults to True, by default True
    limit_tracks : bool, optional
        Limits the number of sampled tracks to env.graph.num_nodes_layerwise.max(), by default False
    train_mode : bool, optional
        Enable training mode for network, by default False

    Returns
    -------
    Union[ParallelEpisodes, MARLEpisodes]
        N sampled trajectories if full_rollout = False (determined by the number of instances 
        of the parallel environment) or all reconstructed trajectories.
    """
    args = locals()
    episodes = ParallelEpisodes(full_rollout=full_rollout, evaluate=evaluate) \
                if not is_multi_agent(actor_critic) \
                else MARLEpisodes(evaluate=evaluate)
    
    stepwise_generator = stepwise_sample_trajectories(**args, yield_last=True)
    
    for step in stepwise_generator:
        if not torch.all(step["done"]):
            episodes.update(step["obs"], step["act"], step["log_probs"], step["entropy"], 
                            step["values"], step["hidden"],
                            step["done"], step["seed"])
        else:
            episodes.finish(step["obs"])
            
    return episodes