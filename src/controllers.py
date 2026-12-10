"""Controllers behind one interface, shared by every evaluation script.
    ctrl.reset() at episode start; ctrl.act(obs) -> action in [-1,1]^2; ctrl.spikes -> spikes in the last step (SNN)."""
import numpy as np

DEFAULT_SPEED = 3.5            # m/s: the bike is unstable here, so control is actually needed
PD_KP, PD_KD, PD_KV = 15.0, 20.0, 50.0


class PDController:
    name = "PD"
    spikes = 0.0

    def __init__(self, speed=DEFAULT_SPEED, kp=PD_KP, kd=PD_KD, kv=PD_KV):
        self.speed, self.kp, self.kd, self.kv = speed, kp, kd, kv

    def reset(self):
        pass

    def act(self, obs):
        steer = -(self.kp * obs[0] + self.kd * obs[1]) / 10.0
        drive = self.kv * (self.speed - obs[4]) / 200.0
        return np.clip([steer, drive], -1.0, 1.0).astype(np.float32)


class SACController:
    name = "SAC"
    spikes = 0.0

    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def act(self, obs):
        a, _ = self.model.predict(obs, deterministic=True)
        return np.clip(a, -1.0, 1.0).astype(np.float32)


class SNNController:
    name = "SNN"

    def __init__(self, net):
        import torch
        self.torch, self.net, self.spikes = torch, net, 0.0

    def reset(self):
        n = self.net
        self.m1, self.m2, self.mo = n.lif1.init_leaky(), n.lif2.init_leaky(), n.lif_out.init_leaky()

    def act(self, obs):
        t = self.torch
        with t.no_grad():
            val, self.m1, self.m2, self.mo, s1, s2, so = self.net(t.FloatTensor(obs).unsqueeze(0), self.m1, self.m2, self.mo)
        self.spikes = float(s1.sum() + s2.sum() + so.sum())
        return t.tanh(val).numpy()[0].astype(np.float32)


def load_snn(path="models/snn_actor.pt"):
    import torch
    from snn_policy import SpikingActor
    net = SpikingActor(obs_dim=5, action_dim=2, hidden_dim=64)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return SNNController(net)
