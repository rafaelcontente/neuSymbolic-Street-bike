import torch
import torch.nn as nn
import numpy as np

class _MLPNet(nn.Module):
    def __init__(self, obs_dim=5, action_dim=2, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
    def forward(self, x):
        return self.net(x)

class MLPController:
    def __init__(self, obs_dim=5, action_dim=2, hidden_dim=64):
        self.net = _MLPNet(obs_dim, action_dim, hidden_dim)
        self.name = "MLP"
        self.spikes = 0.0
    
    def act(self, obs):
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            action = self.net(obs_t).squeeze(0).numpy()
        return action.astype(np.float32)
    
    def reset(self):
        pass
