import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class SpikingActor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=64):
        super().__init__()
        # Surrogate gradient for backpropagation through time
        spike_grad = surrogate.fast_sigmoid()
        
        # Layer 1
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=spike_grad, learn_beta=True)
        
        # Layer 2
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=spike_grad, learn_beta=True)
        
        # Output Layer
        self.fc_out = nn.Linear(hidden_dim, action_dim)
        self.lif_out = snn.Leaky(beta=0.9, spike_grad=spike_grad, learn_beta=True)

    def forward(self, x, mem1, mem2, mem_out):
        # Forward pass through time step
        cur1 = self.fc1(x)
        spk1, mem1 = self.lif1(cur1, mem1)
        
        cur2 = self.fc2(spk1)
        spk2, mem2 = self.lif2(cur2, mem2)
        
        cur_out = self.fc_out(spk2)
        spk_out, mem_out = self.lif_out(cur_out, mem_out)
        
        # Return membrane potential for continuous action, plus memories for next step
        return cur_out, mem1, mem2, mem_out, spk1, spk2, spk_out
