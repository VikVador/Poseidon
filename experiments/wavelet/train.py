r"""Train the wavelet flow emulator p(w_{t+1} | w_t, d) of the daily states of the northwestern shelf."""

import argparse
import math
import time
import torch
import wandb

from omegaconf import OmegaConf
from pathlib import Path
from shaggy.optimizers.gradients import safe_gradient_step
from shaggy.optimizers.soap import SOAP
from shaggy.tools import save
from shaggy.training import has_stagnated, load_state, save_state
from torch import Tensor

import poseidon

from poseidon.config import PATH_MODELS
from poseidon.tools import (
    generate_run_name,
    get_wandb_hyperparameters,
    load_configuration,
    schedule_training,
)
from poseidon.training import get_run_id, submit_resume
from poseidon.wavelets.data import (
    CHANNELS,
    PairSampler,
    fixed_days,
    fixed_pairs,
    increment_scale,
    load_period,
    sea_mask,
)
from poseidon.wavelets.flow import WaveletFlow
from poseidon.wavelets.network import WaveletUNet
from poseidon.wavelets.transform import WaveletTransform

# Surface channel of each variable: oxygen, chlorophyll, salinity and temperature
SURFACE = [0, 32, 64, 96]


def create_emulator(config_wavelet: dict, config_model: dict, config_data: dict) -> WaveletFlow:
    r"""Create the emulator of a configuration.

    Arguments:
        config_wavelet : Mother wavelet and number of scales.
        config_model   : Width of the modulation and channels and blocks of each level of the U-Net.
        config_data    : Target of the flow, 'state' or 'increment'.

    Returns:
        emulator : Wavelet flow, its network and its transform.
    """

    transform = WaveletTransform((128, 256), config_wavelet["wavelet"], config_wavelet["scales"])
    network = WaveletUNet(
        CHANNELS,
        config_wavelet["scales"],
        mod_features=config_model["mod_features"],
        hid_channels=tuple(config_model["hid_channels"]),
        hid_blocks=tuple(config_model["hid_blocks"]),
        upsampling=config_model.get("upsampling", "nearest"),
        stem_norm=config_model.get("stem_norm", False),
    )

    increment = config_data.get("target", "state") == "increment"

    return WaveletFlow(network, transform, CHANNELS if increment else None)


def warmup_cosine_restarts(
    optimizer: torch.optim.Optimizer, lr_peak: float, lr_end: float, warmup_steps: int, period: int
) -> torch.optim.lr_scheduler.LambdaLR:
    r"""Build a linear warmup followed by a periodic cosine, restarting from its peak every period.

    Arguments:
        optimizer    : Optimizer whose learning rate is scheduled, created with lr_peak.
        lr_peak      : Learning rate at the end of the warmup and at each restart.
        lr_end       : Learning rate at the end of each period.
        warmup_steps : Number of steps of the linear warmup from lr_peak / 10.
        period       : Number of steps of each cosine.

    Returns:
        scheduler : Learning rate scheduler.
    """

    # Security
    assert period > 0, f"ERROR - period must be > 0, got {period}."

    def factor(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * step / warmup_steps
        phase = ((step - warmup_steps) % period) / period
        return (lr_end + (lr_peak - lr_end) * 0.5 * (1 + math.cos(math.pi * phase))) / lr_peak

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def validate(emulator: WaveletFlow, days: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    r"""Loss of each scale on fixed pairs, with fixed flow times and noise, so that its values compare.

    Arguments:
        emulator : Wavelet flow.
        days     : Current states, next states and dates of the pairs.

    Returns:
        loss : Loss of each scale (J,).
    """

    emulator.eval()
    with (
        torch.autocast("cuda", dtype=torch.bfloat16),
        torch.random.fork_rng(devices=[days[0].device]),
    ):
        torch.manual_seed(0)
        # Each pair is seen at 8 flow times spread over [0, 1]
        tau = (torch.arange(8, device=days[0].device) + 0.5) / 8
        losses = [emulator.loss(*days, tau=t.expand(len(days[0])), per_scale=True) for t in tau]
    emulator.train()

    return torch.stack(losses).mean(0)


@torch.no_grad()
def pushforward(
    emulator: WaveletFlow, sampler: PairSampler, size: int, days_max: int, steps: int
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Draw pairs whose current state is predicted by the emulator a few days after a simulated one.

    Arguments:
        emulator : Wavelet flow.
        sampler  : Pairs of the training period.
        size     : Number of pairs.
        days_max : Largest number of predicted days, the number being drawn between 1 and it.
        steps    : Number of solver steps per predicted day.

    Returns:
        x      : Predicted states (B, C, Y, X).
        x_next : Simulated states of the next days (B, C, Y, X).
        date   : Sin/cos of the progress of the year of the predicted states (B, 2).
    """

    days = int(torch.randint(1, days_max + 1, ()))
    states, dates = sampler.sequence(size, days + 1)
    mask = sea_mask(states.device)

    # The predictions are not differentiated, the emulator learns to bring its own states back to the simulation
    x = states[:, 0]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(days):
            x = emulator.sample(x, dates[:, k], steps=steps, order=3) * mask

    return x.float(), states[:, -1], dates[:, -2]


def save_flow(
    emulator: WaveletFlow,
    days: tuple[Tensor, Tensor, Tensor],
    date: str,
    train: dict,
    path: Path,
) -> None:
    r"""Save the flow of one prediction of a training day, at the surface, for an animation.

    Arguments:
        emulator : Wavelet flow.
        days     : Current states, next states and dates of the fixed training pairs, the middle one being drawn.
        date     : Date of the current state of the middle pair.
        train    : Training configuration, with the steps and the order of the sampler.
        path     : File of the flow.
    """

    i = len(days[0]) // 2
    flow, estimates = [], []
    emulator.eval()
    with (
        torch.autocast("cuda", dtype=torch.bfloat16),
        torch.random.fork_rng(devices=[days[0].device]),
    ):
        torch.manual_seed(0)
        emulator.sample(
            days[0][i : i + 1],
            days[2][i : i + 1],
            train["sampling_steps"],
            train["sampling_order"],
            path=flow,
            estimates=estimates,
        )
    emulator.train()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "flow": torch.cat(flow)[:, SURFACE].cpu(),
            "estimates": torch.cat(estimates)[:, SURFACE].cpu(),
            "truth": days[1][i, SURFACE].cpu(),
            "date": date,
            "standardization": train["standardization"],
        },
        path,
    )


def training(config: dict) -> None:
    r"""Train one configuration on one GPU, until its validation loss stagnates.

    Arguments:
        config : Sections WandB, Data, Wavelet, Model and Training of the configuration.
    """

    device = torch.device("cuda")
    data, train = config["Data"], config["Training"]
    torch.manual_seed(train["seed"])

    # The training period stays on the GPU, or on the CPU when it is long (batches moved to the GPU)
    standardization = data.get("standardization", "global")
    train["standardization"] = standardization
    sampler_train = PairSampler(
        *load_period(*data["dates_training"], data.get("states_device", "cuda"), standardization),
        device=device,
    )
    sampler_valid = PairSampler(*load_period(*data["dates_validation"], device, standardization))

    emulator = create_emulator(config["Wavelet"], config["Model"], data).to(device)
    if emulator.increment:
        emulator.scale.copy_(increment_scale(sampler_train))
    # Starting from the weights of another run saves time, the scale of the increments being kept
    if train.get("init_weights"):
        weights = torch.load(
            PATH_MODELS / train["init_weights"] / "model.pth",
            map_location=device,
            weights_only=True,
        )
        # Only the weights of the same shape are kept, e.g. the shared levels of a U-Net with more scales
        own = emulator.state_dict()
        weights = {
            k: v
            for k, v in weights.items()
            if k != "scale" and k in own and v.shape == own[k].shape
        }
        emulator.load_state_dict(weights, strict=False)
        print(
            f"Weights of {train['init_weights']}: {len(weights)} of {len(own)} tensors loaded",
            flush=True,
        )
    parameters = sum(p.numel() for p in emulator.parameters()) / 1e6
    name = f"WFM_{config['Wavelet']['wavelet']}_J{config['Wavelet']['scales']}_hc{config['Model']['hid_channels'][0]}"
    name += f"_{data.get('target', 'state')}_{standardization}"
    if config["Model"].get("upsampling", "nearest") != "nearest" or config["Model"].get(
        "stem_norm", False
    ):
        name += f"_{config['Model'].get('upsampling', 'nearest')}_stemnorm{int(config['Model'].get('stem_norm', False))}"
    if train.get("pushforward_days", 0) > 0:
        name += f"_pf{train['pushforward_days']}"
    # The jobs of a same training share their run name, the next one being submitted if this one is stopped
    run_name = generate_run_name(name, run_id=get_run_id())
    folder = PATH_MODELS / run_name
    submit_resume(config["Cluster"]["restarts"])

    if train["optimizer"] == "soap":
        optimizer = SOAP(
            emulator.parameters(),
            lr=train["learning_rate"],
            weight_decay=train["weight_decay"],
            max_precond_size=1024,
        )
    else:
        optimizer = torch.optim.AdamW(
            emulator.parameters(),
            lr=train["learning_rate"],
            weight_decay=train["weight_decay"],
            betas=(0.9, 0.999),
        )
    scheduler = warmup_cosine_restarts(
        optimizer,
        train["learning_rate"],
        train["learning_rate_end"],
        train["warmup_steps"],
        train["restart_period"],
    )

    run = wandb.init(
        **config["WandB"],
        name=run_name,
        id=run_name,
        resume="allow",
        config=get_wandb_hyperparameters(config) | {"parameters [M]": parameters},
    )
    print(
        f"{run_name}: {parameters:.1f} M parameters, {len(sampler_train)} training and {len(sampler_valid)} validation pairs",
        flush=True,
    )

    history, best, first = [], math.inf, 1
    if (folder / "state.pt").exists():
        state = load_state(folder / "state.pt", device)
        emulator.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best, first = state["history"], state["best"], state["step"] + 1
        print(f"Continuing from step {state['step']}", flush=True)

    # Fixed days of the training and of the next year, to follow the losses on the same days
    days_train = fixed_pairs(sampler_train, train["days_validation"])
    days_valid = fixed_pairs(sampler_valid, train["days_validation"])
    day_animation = fixed_days(sampler_train, train["days_validation"])[
        train["days_validation"] // 2
    ]

    # The first prediction is saved at the start of the job, then every minutes_animation
    start, snapshot = time.time(), 0.0
    for step in range(first, train["steps_max"] + 1):
        x, x_next, date = sampler_train.batch(train["batch_size"])
        # Half of the batch starts from states predicted by the emulator, to learn from its own errors
        if train.get("pushforward_days", 0) > 0:
            half = train["batch_size"] // 2
            predicted = pushforward(
                emulator,
                sampler_train,
                half,
                train["pushforward_days"],
                train["pushforward_steps"],
            )
            x, x_next, date = (
                torch.cat([a[half:], b]) for a, b in zip((x, x_next, date), predicted, strict=True)
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = emulator.loss(x, x_next, date)
        loss.backward()
        safe_gradient_step(optimizer=optimizer, grad_clip=train["grad_clip"])
        scheduler.step()

        if step % train["steps_logging"] == 0:
            run.log(
                {
                    "Training/Loss": loss.item(),
                    "Training/Learning rate": scheduler.get_last_lr()[0],
                    "Training/Seconds per step": (time.time() - start) / (step - first + 1),
                },
                step=step,
            )

        if step % train["steps_validation"] == 0:
            losses = {
                "Validation (training days)": validate(emulator, days_train),
                "Validation (next year)": validate(emulator, days_valid),
            }
            history.append(losses["Validation (next year)"].mean().item())
            run.log(
                {f"{name}/Loss": loss.mean().item() for name, loss in losses.items()}
                | {
                    f"{name}/Loss (scale {j + 1})": loss[j].item()
                    for name, loss in losses.items()
                    for j in range(len(loss))
                },
                step=step,
            )
            print(
                f"step {step:6d} | training {loss.item():.4f}"
                + "".join(
                    f" | {name.lower()} {value.mean():.4f}" for name, value in losses.items()
                )
                + f" | {(time.time() - start) / (step - first + 1):.2f} s per step",
                flush=True,
            )

            if history[-1] < best:
                best = history[-1]
                save(emulator, OmegaConf.create(config), folder / "best-validation")
            save(emulator, OmegaConf.create(config), folder / "last")
            state = {
                "model": emulator.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "best": best,
                "step": step,
            }
            save_state(folder / "state.pt", state)
            # With so few days the validation measures the generalization, not the learning: its stop is optional
            stop = train["stopping_window"] is not None
            if stop and has_stagnated(
                history, train["stopping_window"], train["stopping_threshold"]
            ):
                print(f"Validation stagnated at step {step}", flush=True)
                break

        # A prediction of a training day, step by step, drawn on the login node into an animation
        if time.time() - snapshot > 60 * train["minutes_animation"]:
            snapshot = time.time()
            save_flow(
                emulator,
                days_train,
                day_animation,
                train,
                folder / "animations" / f"flow-{step:06d}.pt",
            )

    save(emulator, OmegaConf.create(config), folder / "last")
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the wavelet flow emulator of the shelf.")
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration.")
    parser.add_argument(
        "--backend",
        choices=["async", "slurm"],
        default="slurm",
        help="Run here (async) or submit with dawgz.",
    )
    args = parser.parse_args()
    configs = load_configuration(args.config)

    def train(i: int = 0) -> None:
        r"""Train the i-th configuration.

        Arguments:
            i : Index of the configuration.
        """

        training(configs[i])

    if args.backend == "async":
        for i in range(len(configs)):
            train(i)
    else:
        schedule_training(
            train,
            name="POS-WFM",
            config_cluster=configs[0]["Cluster"],
            modules=[poseidon],
            array=len(configs),
        )
