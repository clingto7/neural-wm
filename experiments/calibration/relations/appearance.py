"""Static appearance refinement on frame zero only. No geometry or group input."""
import torch


def refine(s):
    color = torch.logit(s.color,eps=1.e-4).requires_grad_()
    alpha = torch.logit(s.alpha).requires_grad_()
    log_scale = torch.zeros_like(alpha,requires_grad=True)
    opt = torch.optim.Adam([dict(params=[color],lr=.09),dict(params=[alpha],lr=.12),
                            dict(params=[log_scale],lr=.055)])
    prior = s.scale
    history = []
    for _ in range(60):
        opt.zero_grad()
        s.alpha = alpha.sigmoid()
        s.scale = prior*log_scale.clamp(-1.,1.).exp()
        loss = (s.render(s.x,color.sigmoid())-s.ref[0]).square().sum()
        loss.backward()
        opt.step()
        history.append(loss.item())
    s.alpha = alpha.detach().sigmoid()
    s.scale = prior*log_scale.detach().clamp(-1.,1.).exp()
    s.color = color.detach().sigmoid()
    s.zero = s.render(s.x)
    return history
