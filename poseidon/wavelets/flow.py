r"""Optimal-transport conditional flow matching in the wavelet space: loss, sampler and autoregressive rollout."""

import torch
import torch.nn as nn

from torch import Tensor

from poseidon.wavelets.transform import WaveletTransform

# fmt: off
#
# ----- Weights of the velocities of the current and previous steps, per order of the Adams-Bashforth solver
#
COEFFICIENTS_AB = {
    1 : [1.0],
    2 : [3 / 2, -1 / 2],
    3 : [23 / 12, -16 / 12, 5 / 12],
}
# fmt: on


class WaveletFlow(nn.Module):
    r"""Creates the emulator p(w_{t+1} | w_t, d): one flow per wavelet scale, sharing the flow time and the network.

    Arguments:
        network   : Velocity network, e.g. WaveletUNet, mapping (current, interpolant, tau, date) to velocities.
        transform : Wavelet transform of the states.
    """

    def __init__(self, network: nn.Module, transform: WaveletTransform) -> None:
        super().__init__()

        self.network = network
        self.transform = transform

    def coefficients(self, x: Tensor) -> list[Tensor]:
        r"""Wavelet coefficients of states, the four sub-bands of each scale packed in the channels.

        Arguments:
            x : States (B, C, Y, X).

        Returns:
            w : Coefficients of each scale j, (B, 4C, Y_j, X_j).
        """

        # The transform stays in float32 under autocast: its matrix products would lose the small coefficients in bfloat16
        with torch.autocast(x.device.type, enabled=False):
            return [w.flatten(1, 2) for w in self.transform(x.float())]

    def states(self, w: list[Tensor]) -> Tensor:
        r"""States from their packed wavelet coefficients.

        Arguments:
            w : Coefficients of each scale j, (B, 4C, Y_j, X_j).

        Returns:
            x : States (B, C, Y, X).
        """

        with torch.autocast(w[0].device.type, enabled=False):
            return self.transform.inverse([c.float().unflatten(1, (-1, 4)) for c in w])

    def loss(
        self,
        x: Tensor,
        x_next: Tensor,
        date: Tensor,
        tau: Tensor | None = None,
        per_scale: bool = False,
    ) -> Tensor:
        r"""Compute the flow matching loss, each sub-band of each scale normalized by the variance of its velocity.

        Arguments:
            x      : Current states (B, C, Y, X).
            x_next : Next states (B, C, Y, X).
            date   : Sin/cos of the progress of the year of the current states (B, 2).
            tau       : Flow times (B,), uniform in [0, 1] if None.
            per_scale : Whether to return the loss of each scale instead of their mean.

        Returns:
            loss : Mean over the scales, the sub-bands, the channels and the batch (Eq. 11 and 12), or (J,).
        """

        current, target = self.coefficients(x), self.coefficients(x_next)
        if tau is None:
            tau = torch.rand(len(x), device=x.device)
        t = tau[:, None, None, None]

        # The straight path from the noise to the next state has the constant velocity w_{t+1} - noise
        noise = [torch.randn_like(w) for w in target]
        interpolant = [t * w + (1 - t) * n for w, n in zip(target, noise, strict=True)]
        velocity = [w - n for w, n in zip(target, noise, strict=True)]
        prediction = self.network(current, interpolant, tau, date)

        losses = []
        for u_hat, u in zip(prediction, velocity, strict=True):
            # Sub-bands differ in energy by orders of magnitude, each one is weighted by its own spatial variance
            error = (u_hat.float() - u).square().mean((-2, -1))
            variance = u.var((-2, -1)).detach().clamp(min=1e-4)
            losses.append((error / variance).mean())

        return torch.stack(losses) if per_scale else torch.stack(losses).mean()

    @torch.no_grad()
    def sample(
        self, x: Tensor, date: Tensor, steps: int = 50, order: int = 3, path: list | None = None
    ) -> Tensor:
        r"""Sample the next states with an Adams-Bashforth solver of the flow, from noise at every scale (Eq. 13).

        The order 1 is the Euler solver of the paper. The order 3 (as zABSampler in azula) costs the same number of
        network calls, reusing the velocities of the previous steps; its first steps use the orders 1 and 2.

        Arguments:
            x     : Current states (B, C, Y, X).
            date  : Sin/cos of the progress of the year of the current states (B, 2).
            steps : Number of steps N, uniform in flow time.
            order : Order of the Adams-Bashforth solver, 1, 2 or 3.
            path  : List receiving the states of the flow at every step, from the noise to the sample, if given.

        Returns:
            x_next : Next states (B, C, Y, X).
        """

        # Security
        assert order in COEFFICIENTS_AB, (
            f"ERROR - order must be one of {list(COEFFICIENTS_AB)}, got {order}."
        )

        current = self.coefficients(x)
        w = [torch.randn_like(c) for c in current]
        history = []
        if path is not None:
            path.append(self.states(w))
        for n in range(steps):
            tau = torch.full((len(x),), n / steps, device=x.device)
            history = [[v.float() for v in self.network(current, w, tau, date)]] + history[
                : order - 1
            ]
            weights = COEFFICIENTS_AB[len(history)]
            w = [
                c + sum(a * h[k] for a, h in zip(weights, history, strict=True)) / steps
                for k, c in enumerate(w)
            ]
            if path is not None:
                path.append(self.states(w))

        return self.states(w)

    @torch.no_grad()
    def rollout(
        self, x: Tensor, dates: Tensor, mask: Tensor, steps: int = 50, order: int = 3
    ) -> Tensor:
        r"""Emulate a trajectory autoregressively, the land set back to zero after each day.

        Arguments:
            x     : Initial states (B, C, Y, X).
            dates : Sin/cos of the progress of the year of each day but the last (T, B, 2).
            mask  : Sea mask (C, Y, X).
            steps : Number of solver steps per day.
            order : Order of the Adams-Bashforth solver.

        Returns:
            trajectory : States (B, T + 1, C, Y, X), the initial state first.
        """

        trajectory = [x]
        for date in dates:
            trajectory.append(self.sample(trajectory[-1], date, steps, order) * mask)

        return torch.stack(trajectory, dim=1)
