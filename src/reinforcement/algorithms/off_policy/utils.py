from typing import Union, Tuple

from torch import nn

from src.reinforcement.models.actor_critic import ActorCriticBase, MixingNetworkBase, has_factored_value_function

def soft_update_network_parameters(local_net: nn.Module, target_net: nn.Module, tau: float):
    for target_param, local_param in zip(target_net.parameters(), local_net.parameters()):
        target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)


def soft_update_target_network(local_actor_critic: Union[ActorCriticBase, Tuple[ActorCriticBase, MixingNetworkBase]], 
                          target_actor_critic: Union[ActorCriticBase, Tuple[ActorCriticBase, MixingNetworkBase]],
                          tau: float):
    if (has_factored_value_function(local_actor_critic) and
        has_factored_value_function(target_actor_critic)):
        
        soft_update_network_parameters(local_actor_critic[0], target_actor_critic[0], tau)
        soft_update_network_parameters(local_actor_critic[1], target_actor_critic[1], tau)
        return
    
    soft_update_network_parameters(local_actor_critic, target_actor_critic, tau)