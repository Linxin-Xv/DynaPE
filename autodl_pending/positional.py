"""Adjacent 2D blocks. Input shape [batch, heads, time, channels]."""
import math
import torch
from torch import nn


class Dynamics(nn.Module):
    def __init__(self, kind, heads, dim):
        super().__init__()
        if dim % 2:
            raise ValueError("head dimension must be even")
        self.kind = kind
        i = torch.arange(0, dim, 2).float()
        self.register_buffer("omega", 10000 ** (-i / dim))
        half = torch.logspace(math.log10(16), math.log10(2048), len(i))
        alpha = math.log(2) / half
        if kind in ("nope", "rope", "sinusoidal", "alibi", "adaptive_time"):
            alpha.zero_()
        elif kind == "xpos":
            alpha = -torch.log((i + .4 * dim) / (1.4 * dim)) / 512
        elif kind == "fixed":
            alpha.fill_(math.log(2) / 128)
        elif kind == "low_protect":
            alpha[(len(i)+1)//2:] = 0
        elif kind == "hybrid":
            alpha[1::2] = 0
        elif kind in ("learnable", "learnable_freq"):
            self.raw = nn.Parameter(torch.logit(alpha / .05).repeat(heads, 1))
            if kind == "learnable_freq":
                self.freq_logit = nn.Parameter(torch.zeros(heads, len(i)))
        elif kind not in ("multiscale","adaptive_spiral","matrix_block","selective_decay","dual_clock"):
            raise ValueError(kind)
        self.register_buffer("fixed_alpha", alpha)

    def rates(self):
        return .05 * self.raw.sigmoid() if hasattr(self, "raw") else self.fixed_alpha[None]

    def frequencies(self):
        return self.omega * (2 * self.freq_logit.sigmoid() if hasattr(self, "freq_logit") else 1)

    def transform(self, x, positions, center, key=False, decay=None):
        if self.kind in ("nope", "sinusoidal", "alibi"):
            return x
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        t = (positions - center).to(dtype).unsqueeze(-1)
        if positions.ndim == 2:
            t = t.unsqueeze(1)
        angle = t * self.frequencies().reshape(-1, 1, x.shape[-1] // 2)
        dt = t if decay is None else decay.to(dtype).unsqueeze(-1)
        exponent = dt * self.rates()[:, None] * (1 if key else -1)
        scale = exponent.exp()
        a, b = x.to(dtype).unflatten(-1, (-1, 2)).unbind(-1)
        if self.kind=="matrix_block":
            # G = -alpha I + A, A^2 = -(omega^2 - delta^2) I.
            omega=self.frequencies().to(dtype)
            delta=.5*torch.minimum(self.rates().to(dtype),omega)
            nu=(omega.square()-delta.square()).sqrt()
            phase=t*nu
            c=phase.cos()
            sin_over_nu=phase.sin()/nu
            shear=sin_over_nu*delta*(1 if key else -1)
            rotation=sin_over_nu*omega
            return torch.stack((((c+shear)*a-rotation*b)*scale,
                                (rotation*a+(c-shear)*b)*scale),-1).flatten(-2)
        c, s = angle.cos(), angle.sin()
        return torch.stack(((a*c-b*s)*scale, (a*s+b*c)*scale), -1).flatten(-2)


def relative_score(q, k, gap, alpha, omega):
    """Independent 2x2 matrix reference for one causal pair, one head."""
    angle = -gap * omega
    c, s = angle.cos(), angle.sin()
    rotation = torch.stack((c, -s, s, c), -1).reshape(-1, 2, 2)
    product = torch.einsum("id,ide,ie->i", q.reshape(-1, 2), rotation, k.reshape(-1, 2))
    return ((-gap * alpha).exp() * product).sum() / math.sqrt(q.numel())
