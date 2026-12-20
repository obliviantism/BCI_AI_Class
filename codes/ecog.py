"""Floating-point IND (BrainDistill §2.3) and EEGNet-8,2 for 2-s ECoG."""
import numpy as np
import torch
from scipy.signal import fftconvolve
from torch import nn
from torch.nn import functional as F

FREQS = (10, 20, 40, 60, 80, 100, 125)


def tokens(x, freqs=FREQS, *, edge_correct=False):
    """Window-only, unit-energy, 5-cycle Morlet power, channel-major inside tokens."""
    z = x.numpy().astype(np.float64)
    z = (z-z.mean(-1, keepdims=True)) / z.std(-1, keepdims=True).clip(1e-8)
    bands = []
    for hz in freqs:
        sigma = 5/(2*np.pi*hz)
        radius = int(np.ceil(5*sigma*500))
        t = np.arange(-radius, radius+1)/500
        w = np.exp(2j*np.pi*hz*t - .5*(t/sigma)**2)
        w /= np.linalg.norm(w)
        values = fftconvolve(z, w[None,None,:], mode="same", axes=-1)
        power = abs(values)**2
        if edge_correct:
            # Fraction of kernel energy supported by the observed 2-second signal.
            support = fftconvolve(np.ones(1000), abs(w)**2, mode="same")
            power /= support.clip(1e-8)
        bands.append(power.reshape(len(x),64,10,100).mean(-1))
    out = np.stack(bands, -1).transpose(0,2,1,3).reshape(len(x),10,64*len(freqs))
    return torch.from_numpy(out.astype(np.float32))


class LinearBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(32,96,bias=False)
        self.proj = nn.Linear(32,32,bias=False)
        self.norm1, self.norm2 = nn.LayerNorm(32), nn.LayerNorm(32)
        self.ff = nn.Sequential(nn.Linear(32,128,bias=False), nn.ReLU(),
                                nn.Linear(128,32,bias=False))

    def forward(self,x):
        q,k,v = self.qkv(x).chunk(3,dim=-1)
        a = q.relu() @ k.relu().transpose(-1,-2)
        a = a / a.sum(-1,keepdim=True).clamp_min(1e-8)
        x = self.norm1(x+self.proj(a @ v))
        return self.norm2(x+self.ff(x))


class IND(nn.Module):
    def __init__(self, n_freqs=7):
        super().__init__()
        self.embed = nn.Linear(64*n_freqs,32,bias=False)
        self.pos = nn.Parameter(.02*torch.randn(1,10,32))
        self.blocks = nn.Sequential(LinearBlock(),LinearBlock())
        self.head = nn.Linear(32,2)

    def forward(self,x):
        return self.head(self.blocks(self.embed(x)+self.pos).mean(1))


class EEGNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal = nn.Conv2d(1,8,(1,64),bias=False)
        self.bn = nn.BatchNorm2d(8)
        self.spatial = nn.Conv2d(8,16,(64,1),groups=8,bias=False)
        self.tail = nn.Sequential(
            nn.BatchNorm2d(16),nn.ELU(),nn.AvgPool2d((1,4)),nn.Dropout(.25),
            nn.ZeroPad2d((7,8,0,0)),nn.Conv2d(16,16,(1,16),groups=16,bias=False),
            nn.Conv2d(16,16,1,bias=False),nn.BatchNorm2d(16),nn.ELU(),
            nn.AvgPool2d((1,8)),nn.Dropout(.25),nn.Flatten(),nn.Linear(16*31,2))

    def forward(self,x):
        x = self.temporal(F.pad(x[:,None], (31,32,0,0)))
        return self.tail(self.spatial(self.bn(x)))

    @torch.no_grad()
    def constrain(self):
        self.spatial.weight.renorm_(2,0,1.)
        self.tail[-1].weight.renorm_(2,0,.25)


def moments(x):
    """Sufficient statistics of zero-padded temporal patches for the first BN."""
    p = F.pad(x, (31,32)).unfold(-1,64,1).flatten(1,2).contiguous()
    return p.mean(1), (p.transpose(1,2) @ p)/p.shape[1]


class FastEEGNet(EEGNet):
    """Equivalent CPU path: commute the two linear filters, preserving BN statistics."""
    def forward(self, x, mean=None, gram=None):
        w = self.temporal.weight[:,0,0,:]
        s = self.spatial.weight[:,0,:,0]
        bn = self.bn
        if self.training:
            if mean is None:
                mean, gram = moments(x)
            mu = w @ mean.mean(0)
            var = ((w @ gram.mean(0))*w).sum(-1).sub(mu.square()).clamp_min(0)
            with torch.no_grad():
                n = x.numel()
                bn.num_batches_tracked.add_(1)
                bn.running_mean.lerp_(mu, bn.momentum)
                bn.running_var.lerp_(var*(n/(n-1)), bn.momentum)
        else:
            mu, var = bn.running_mean, bn.running_var
        gain = bn.weight * torch.rsqrt(var+bn.eps)
        shift = bn.bias - gain*mu
        z = s @ x
        filt = (w*gain[:,None]).repeat_interleave(2,dim=0)
        spectrum = torch.fft.rfft(z, n=1080) * torch.fft.rfft(filt.flip(-1), n=1080)
        out = torch.fft.irfft(spectrum, n=1080)[...,32:1032]
        out = out + (shift.repeat_interleave(2)*s.sum(1))[None,:,None]
        return self.tail(out.unsqueeze(2))
