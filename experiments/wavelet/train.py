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

import poseidon

from poseidon.config import PATH_MODELS
from poseidon.tools import (
    generate_run_name,
    get_wandb_hyperparameters,
    load_configuration,
    schedule_training,
)
from poseidon.training import get_run_id, submit_resume
from poseidon.wavelets.data import CHANNELS, PairSampler, load_period
from poseidon.wavelets.flow import WaveletFlow
from poseidon.wavelets.network import WaveletUNet
from poseidon.wavelets.transform import WaveletTransform


def create_emulator(config_wavelet: dict, config_model: dict) -> WaveletFlow:
    r"""Create the emulator of a configuration.

    Arguments:
        config_wavelet : Mother wavelet and number of scales.
        config_model   : Width of the modulation and channels and blocks of each level of the U-Net.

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
    )

    return WaveletFlow(network, transform)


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


def training(config: dict) -> None:
    r"""Train one configuration on one GPU, until its validation loss stagnates.

    Arguments:
        config : Sections WandB, Data, Wavelet, Model and Training of the configuration.
    """

    device = torch.device("cuda")
    data, train = config["Data"], config["Training"]
    torch.manual_seed(train["seed"])

    # The periods are small enough to stay on the GPU
    sampler_train = PairSampler(*load_period(*data["dates_training"], device=device))
    sampler_valid = PairSampler(*load_period(*data["dates_validation"], device=device))

    emulator = create_emulator(config["Wavelet"], config["Model"]).to(device)
    parameters = sum(p.numel() for p in emulator.parameters()) / 1e6
    name = f"WFM_{config['Wavelet']['wavelet']}_J{config['Wavelet']['scales']}_hc{config['Model']['hid_channels'][0]}"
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

    start = time.time()
    for step in range(first, train["steps_max"] + 1):
        x, x_next, date = sampler_train.batch(train["batch_size"])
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
            # The same batches, flow times and noise at every validation, so that its values compare
            generator = torch.Generator().manual_seed(0)
            emulator.eval()
            with (
                torch.no_grad(),
                torch.autocast("cuda", dtype=torch.bfloat16),
                torch.random.fork_rng(devices=[device]),
            ):
                torch.manual_seed(0)
                losses = [
                    emulator.loss(*sampler_valid.batch(train["batch_size"], generator)).item()
                    for _ in range(train["batches_validation"])
                ]
            emulator.train()
            history.append(sum(losses) / len(losses))
            run.log({"Validation/Loss": history[-1]}, step=step)
            print(
                f"step {step:6d} | training {loss.item():.4f} | validation {history[-1]:.4f} | {(time.time() - start) / (step - first + 1):.2f} s per step | {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
                flush=True,
            )

            if history[-1] < best:
                best = history[-1]
                save(emulator, OmegaConf.create(config), folder / "best-validation")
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
