import math

import torch


@torch.no_grad()
def sample(model, z, observed, spacing=None, steps=30, guidance=0.2, repeats=2, seed=None):
    """Generate the unobserved modalities of z, shape (B, M, C, *spatial).

    observed is an (M,) or (B, M) bool mask. With no observed modality this is unconditional
    generation and z only gives the output shape. spacing is (B, 3), for the MAISI backbone.
    """
    net, flow, dev = model.net.eval(), model.flow, model.device
    T = float(flow.num_train_timesteps)
    b, m = z.shape[:2]
    obs = torch.as_tensor(observed, dtype=torch.bool, device=dev).expand(b, m)
    completing = bool(obs.any())
    x0 = (z.to(dev).float() * model.scale).flatten(0, 1)
    mask = obs.reshape(-1, *[1] * (x0.dim() - 1))
    w_obs = mask.expand_as(x0).float()
    w_gen = 1 - w_obs
    if spacing is not None:
        spacing = spacing.to(dev)

    gen = None if seed is None else torch.Generator().manual_seed(seed)
    x = torch.randn(x0.shape, generator=gen).to(dev)
    if completing:
        eps = torch.randn(x0.shape, generator=gen).to(dev)

    def velocity(x, t):
        tt = torch.full((x.shape[0],), float(t), device=dev)
        guided = completing and guidance > 0
        with torch.set_grad_enabled(guided):
            x = x.detach().requires_grad_(guided)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                v = net(x, tt, spacing=spacing).float()
            if not guided:
                return v
            # Reconstruction guidance: pull the clean estimate of the observed modalities to the data.
            x0_hat = x + float(t) / T * v
            loss = ((x0_hat - x0) ** 2 * w_obs).sum() / w_obs.sum()
            grad = torch.autograd.grad(loss, x)[0] * w_gen
        rms = (grad.pow(2).sum() / w_gen.sum()).sqrt().clamp_min(1e-12)
        return v.detach() - guidance * grad / rms

    flow.set_timesteps(num_inference_steps=steps, input_img_size_numel=math.prod(x0.shape[2:]))
    times = flow.timesteps
    with model.ema_weights():
        for t, t_next in zip(times, [*times[1:], torch.zeros((), dtype=times.dtype)]):
            if completing:
                tt = torch.full((x.shape[0],), float(t), device=dev)
                x = torch.where(mask, flow.add_noise(original_samples=x0, noise=eps, timesteps=tt), x)
                s = float(t) / T
                for _ in range(repeats - 1):  # resample the unobserved modalities at the same time
                    x0_hat = x + s * velocity(x, t)
                    x = torch.where(mask, x, (1 - s) * x0_hat + s * torch.randn(x.shape, generator=gen).to(dev))
            x, _ = flow.step(velocity(x, t), t, x, t_next)

    x = torch.where(mask, x0, x) / model.scale
    return x.reshape(z.shape).cpu()
