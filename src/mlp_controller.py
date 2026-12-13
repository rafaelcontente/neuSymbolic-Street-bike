"""MLP controller with same parameter count as the SNN, for fair comparison."""
import numpy as np
import torch
import torch.nn as nn
from typing import Optional


class MLPController:
    """MLP baseline with same architecture as SpikingActor (2 hidden layers)."""
    
    def __init__(self, obs_dim: int = 5, action_dim: int = 2, hidden_dim: int = 64):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
        
        self._reset_noise()
    
    def _reset_noise(self):
        """Initialize with same seed as SNN for fair comparison."""
        torch.manual_seed(42)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Forward pass, return action."""
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            action = self.net(obs_t).squeeze(0).numpy()
        return action.astype(np.float32)
    
    def reset(self):
        """No state to reset for MLP."""
        pass
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)
    
    def count_synaptic_ops(self, obs: np.ndarray) -> int:
        """Estimate synaptic operations (MACs) per forward pass."""
        # Linear layers: input_dim * output_dim MACs each
        ops = 0
        ops += self.obs_dim * self.hidden_dim  # first layer
        ops += self.hidden_dim * self.hidden_dim  # second layer
        ops += self.hidden_dim * self.action_dim  # output layer
        return ops
    
    def save(self, path: str):
        torch.save(self.net.state_dict(), path)
    
    def load(self, path: str):
        self.net.load_state_dict(torch.load(path, map_location='cpu'))


def load_mlp(path: str, obs_dim: int = 5, action_dim: int = 2, hidden_dim: int = 64) -> MLPController:
    """Load MLP from checkpoint."""
    ctrl = MLPController(obs_dim, action_dim, hidden_dim)
    ctrl.load(path)
    return ctrl
