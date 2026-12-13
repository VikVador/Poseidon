r"""Launch the training of the diffusion prior p(x | d) of the daily states of the northwestern shelf."""

import argparse
import atexit
import math
import os
import shutil
import signal
import subprocess
import sys
import torch
import torch.distributed as dist
import wandb

from omegaconf import OmegaConf
from pathlib import Path
from shaggy.distributed import reduce_mean, setup_distributed
from shaggy.optimizers.gradients import safe_gradient_step
from shaggy.optimizers.soap import SOAP
from shaggy.schedulers import warmup_cosine_decay
from shaggy.tools import load_config, load_weights, save
from shaggy.training import has_stagnated, load_state, save_state
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import poseidon

from poseidon.config import PATH_DAYS, PATH_MODELS
from poseidon.data.dataloader import get_dataloaders
from poseidon.data.dataset import SPLITS
from poseidon.data.weights import get_weights_date, get_weights_loss
from poseidon.model import (
    LossWeighting,
    create_denoiser,
    errors_denoiser,
    load_matching_weights,
    noise_time,
    sample_time,
    weighted_loss,
)
from poseidon.optimization import PowerEMA, warmup_inverse_sqrt
from poseidon.tools import (
    generate_run_name,
    get_wandb_hyperparameters,
    load_configuration,
    schedule_training,
)
from poseidon.training import get_run_id, stale_copies, submit_resume

# fmt: off
#
# Noise levels at which the validation loss is measured
SIGMAS_VALIDATION = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2]


def copy_days(cache: str | None, local_rank: int, is_distributed: bool) -> Path:
    r"""Copy the preprocessed arrays in the memory of the node, once per node.

    Arguments:
        cache          : Folder in memory or on a local disk, e.g. '/dev/shm/poseidon', None to read PATH_DAYS.
        local_rank     : Rank of the process on its node.
        is_distributed : Whether several processes run.

    Returns:
        path : Folder of the arrays read by the datasets.
    """

    if cache is None:
        return PATH_DAYS

    # The copy belongs to the job, and the memory of the node is given back when it ends, even at its time limit
    path = Path(f"{cache}-{os.environ.get('SLURM_JOB_ID', 'local')}")
    if local_rank == 0:
        # The copies of jobs killed before their cleanup are removed first, so that the memory never fills up
        jobs = subprocess.run(["squeue", "--me", "--noheader", "--format=%A"], capture_output=True, text=True).stdout.split()
        for stale in stale_copies(cache, set(jobs)):
            shutil.rmtree(stale, ignore_errors=True)
        atexit.register(shutil.rmtree, path, ignore_errors=True)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        path.mkdir(parents=True, exist_ok=True)
        # The days of the test are never read during the training, only their dates
        files = [f"{split}.json" for split in SPLITS] + ["training.npy", "validation.npy"]
        for file in files:
            source, target = PATH_DAYS / file, path / file
            if not target.exists() or target.stat().st_size != source.stat().st_size:
                shutil.copyfile(source, target)

    if is_distributed:
        dist.barrier()

    return path


def forward_loss(
    model     : torch.nn.Module,
    batch     : tuple,
    weights   : Tensor,
    device    : torch.device,
    precision : torch.dtype,
    t         : Tensor | None = None,
) -> Tensor:
    r"""Noise the states of a batch and compute the denoising loss.

    Arguments:
        model     : LossModule of the denoiser, possibly wrapped by DDP.
        batch     : States and dates, from PoseidonDataset.
        weights   : Weight of each pixel in the loss (C, Y, X).
        device    : Target device.
        precision : Data type of the computations of the network, bfloat16, float16 or float32.
        t         : Times of the noise levels (B,), uniform if None.

    Returns:
        loss : Denoising loss.
    """

    x    = batch[0].to(device, non_blocking=True)
    date = get_weights_date(batch[1], device=device)

    # The noisy states and the loss stay in float32, only the network runs in the chosen precision
    with torch.amp.autocast(device_type=device.type, dtype=precision, enabled=precision != torch.float32):
        return model(x, weights, t, date)


class LossModule(torch.nn.Module):
    r"""Creates a module computing the denoising loss, such that DDP synchronizes its gradients.

    Arguments:
        denoiser  : Denoiser of the states.
        weighting : Learned log-variance u(σ) of the error (EDM2), None for the plain EDM loss.
    """

    def __init__(self, denoiser: torch.nn.Module, weighting: LossWeighting | None = None) -> None:
        super().__init__()
        self.denoiser  = denoiser
        self.weighting = weighting

    def forward(self, x: Tensor, weights: Tensor, t: Tensor | None, date: Tensor) -> Tensor:
        r"""Compute the denoising loss.

        Arguments:
            x       : Clean standardized states (B, C, Y, X).
            weights : Weight of each pixel in the loss (C, Y, X).
            t       : Times of the noise levels (B,), uniform if None.
            date    : Sin/cos of the progress of the year of the states (B, 2).

        Returns:
            loss : Denoising loss.
        """
        error, log_sigma = errors_denoiser(self.denoiser, x, weights, t, date=date)

        # The plain mean of the errors is the quantity of the validation, logged next to the loss of the weighting
        self.loss_plain = error.mean().detach()

        return weighted_loss(error, log_sigma, self.weighting)


def training(
    config_state    : dict,
    config_training : dict,
    config_model    : dict,
    config_wandb    : dict,
    config_cluster  : dict,
) -> None:
    r"""Launch the training of the diffusion prior.

    Arguments:
        config_state    : Saving option, checkpoint to resume from and whether its optimizer state is resumed too.
        config_training : Batch sizes, optimizer steps, learning rate schedule, EMA, validation and stopping.
        config_model    : Noise levels and architecture of the denoiser.
        config_wandb    : Weights & Biases entity, project and mode.
        config_cluster  : Slurm resources and number of jobs that may resume the training after the first one.
    """

    # Initialize distributed setup
    rank, local_rank, world_size, device, is_distributed = setup_distributed()

    # A job stopped by its time limit leaves the next one waiting in the queue, which resumes the same run
    if rank == 0:
        submit_resume(config_cluster["restarts"])

    (
        saving,
        checkpoint_name,
        resume_optimizer,
        steps_update,
        steps_logging,
        steps_validation,
        steps_checkpoint,
        samples_validation,
        stopping_window,
        stopping_threshold,
        batch_size_per_step,
        batch_size_per_gpu,
        num_workers,
        prefetch_factor,
        cache,
        dates,
        compile_model,
        precision,
        ema_decay,
        lr_start,
        lr_peak,
        lr_end,
        warmup_steps,
    ) = (
        config_state["saving"],
        config_state["checkpoint_name"],
        config_state["resume_optimizer"],
        config_training["steps_update"],
        config_training["steps_logging"],
        config_training["steps_validation"],
        config_training["steps_checkpoint"],
        config_training["samples_validation"],
        config_training["stopping_window"],
        config_training["stopping_threshold"],
        config_training["batch_size_per_step"],
        config_training["batch_size_per_gpu"],
        config_training["num_workers"],
        config_training["prefetch_factor"],
        config_training["cache"],
        config_training["dates"],
        config_training["compile"],
        getattr(torch, config_training["precision"]),
        config_training["ema_decay"],
        config_training["learning_rate_start"],
        config_training["learning_rate_peak"],
        config_training["learning_rate_end"],
        config_training["warmup_steps"],
    )

    # Options of the long trainings (EDM2 and Hang et al., 2024), off by default so that older configurations do not change
    weighting_learned  = config_training.get("loss_weighting_learned", False)
    noise_distribution = config_training.get("noise_distribution", "uniform")
    noise_mu           = config_training.get("noise_mu", 0.0)
    noise_scale        = config_training.get("noise_scale", 1.0)
    lr_schedule        = config_training.get("lr_schedule", "cosine")
    lr_reference       = config_training.get("lr_reference", warmup_steps)
    ema_profile        = config_training.get("ema", "fixed")
    ema_stds           = config_training.get("ema_stds", [0.05, 0.10])
    steps_snapshot     = config_training.get("steps_snapshot", steps_checkpoint)

    # Security
    samples_per_step = batch_size_per_gpu * world_size
    assert lr_schedule in ("cosine", "inverse_sqrt"), f"ERROR - lr_schedule must be 'cosine' or 'inverse_sqrt', got {lr_schedule}."
    assert ema_profile in ("fixed", "power"), f"ERROR - ema must be 'fixed' or 'power', got {ema_profile}."
    assert noise_distribution == "uniform" or config_training.get("sigma_train") is None, "ERROR - sigma_train already sets the training noise levels, keep noise_distribution 'uniform'."
    assert samples_validation % samples_per_step == 0, f"ERROR - samples_validation counts the days of all the GPUs, it must be a multiple of {samples_per_step}, got {samples_validation}."

    # The denoiser is built from scratch or from the configuration of a checkpoint
    config = config_model if checkpoint_name is None else OmegaConf.to_container(load_config(PATH_MODELS / checkpoint_name))

    # The network only sees log(σ), so a checkpoint can be fine-tuned on the noise levels of another schedule
    if checkpoint_name is not None:
        config |= {key: config_model[key] for key in ("schedule", "sigma_min", "sigma_max", "rho", "standardization") if key in config_model}

    # A checkpoint of another architecture gives the blocks of its ViT, the new layers being initialized
    architecture = ("patch_size", "encoder_channels", "date_channels", "mod_features", "hid_blocks", "encoder_blocks", "checkpointing")
    architecture_changed = checkpoint_name is not None and any(config.get(key) != config_model.get(key) for key in architecture[:5])
    if architecture_changed:
        config |= {key: config_model[key] for key in architecture if key in config_model}

    model  = create_denoiser(**config).to(device)
    if architecture_changed:
        state    = torch.load(PATH_MODELS / checkpoint_name / "model.pth", map_location=device, weights_only=True)
        prefixes = {"backbone.vit.": "backbone.unet.bottleneck."} if config.get("encoder_channels") and not any(".unet." in name for name in state) else None
        skipped  = load_matching_weights(model, state, prefixes)
        # New blocks of a deeper ViT start as the identity (zero gates), the blocks of the checkpoint must all be loaded
        renamed = {name.replace(*next(iter(prefixes.items())), 1) if prefixes else name for name in state}
        assert not any(name in renamed and (".vit." in name or ".bottleneck." in name) and (".msa." in name or ".ffn." in name) for name in skipped), f"ERROR - The attention and feed-forward layers of the ViT of the checkpoint must be loaded, got {skipped}."
        print(f"Initialized layers: {sorted({name.rsplit('.', 1)[0] for name in skipped})}")
        model.train()
    elif checkpoint_name is not None:
        model = load_weights(model, PATH_MODELS / checkpoint_name, device=str(device)).train()

    # The validation uses the weights of the training, so that both losses measure the same thing
    weights = get_weights_loss(config_training.get("loss_weighting", "level"), device=device)

    # The Weights & Biases run is named after the architecture, the jobs of a same training sharing its name
    previous_name = None if checkpoint_name is None else Path(checkpoint_name).parts[0]
    run_name      = generate_run_name(f"PRIOR_hc{config['hid_channels']}_hb{config['hid_blocks']}_ps{config['patch_size']}_hd{config.get('head_channels', 0)}" + ("_unet" if config.get("encoder_channels") else ""), previous_name, get_run_id())
    run_path      = PATH_MODELS / run_name

    # The exponential moving average of the weights is the model used for sampling, or the widest of the power
    # averages whose snapshots rebuild an average of any width after the training (reconstruct_ema.py)
    if ema_profile == "power":
        ema = PowerEMA(model, ema_stds)
    else:
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay))

    # The learned weighting of the noise levels is trained with the denoiser but only used in its loss
    weighting = LossWeighting().to(device) if weighting_learned else None

    # A job restarted after a crash or a time limit always resumes exactly where its run stopped
    state_path = run_path / "last" / "state.pt"
    state      = None
    if state_path.exists():
        state = load_state(state_path, device)
        model = load_weights(model, run_path / "last", device=str(device)).train()
        ema.load_state_dict(state["ema"])
        if weighting is not None and state.get("weighting") is not None:
            weighting.load_state_dict(state["weighting"])
        if rank == 0:
            print(f"Resuming {run_name} at update {state['optimizer_step']}", flush=True)
    elif checkpoint_name is not None and resume_optimizer:
        state_path_resumed = PATH_MODELS / checkpoint_name / "state.pt"
        assert state_path_resumed.exists(), f"ERROR - No optimizer state in {checkpoint_name}, use its last/ folder or resume_optimizer: false."
        state = load_state(state_path_resumed, device)

        # Continuing a run also continues its average and its weighting, unless the architecture changed
        if not architecture_changed:
            ema.load_state_dict(state["ema"])
            if weighting is not None and state.get("weighting") is not None:
                weighting.load_state_dict(state["weighting"])
    elif checkpoint_name is not None and weighting is not None:
        # A fresh optimizer still starts from the weighting learned with the checkpoint, kept in the state of its run
        candidates = [PATH_MODELS / checkpoint_name / "state.pt", PATH_MODELS / Path(checkpoint_name).parts[0] / "last" / "state.pt"]
        path = next((p for p in candidates if p.exists()), None)
        learned = None if path is None else load_state(path, device).get("weighting")
        if learned is not None:
            weighting.load_state_dict(learned)
        if rank == 0:
            print(f"Learned weighting {'loaded from ' + str(path) if learned is not None else 'not found, trained from zero'}", flush=True)

    if rank == 0:
        wandb.init(
            **config_wandb,
            name=run_name,
            id=run_name,
            resume="allow",
            config={
                "State"           : config_state,
                "Training"        : config_training,
                "Model"           : config,
                "Cluster"         : config_cluster,
                "Hyperparameters" : get_wandb_hyperparameters({**config_training, **config}),
            },
        )
        # A value logged without an update has no point on the charts, so the size of the model goes in the config
        wandb.config.update({"Trainable Parameters [M]": sum(p.numel() for p in model.parameters()) / 1e6})
        wandb.define_metric("*", step_metric="Informations/Steps Update")
    else:
        wandb.init(mode="disabled")

    # The updates redone after a resume are not logged again, so that the curves continue from their last point
    update_logged = wandb.run.summary.get("Informations/Steps Update", 0) if rank == 0 else 0

    # Number of steps to accumulate gradients before updating model parameters
    steps_gradient_accumulation = max(1, math.ceil(batch_size_per_step / samples_per_step))
    optimizer_step              = 0 if state is None else state["optimizer_step"]
    batches                     = [(steps_update - optimizer_step) * steps_gradient_accumulation, None, None]

    dataloader_training, dataloader_validation, dataloader_check = get_dataloaders(
        batch_size         = batch_size_per_gpu,
        num_workers        = num_workers,
        prefetch_factor    = prefetch_factor,
        batches            = batches,
        shuffle            = [True, False, False],
        infinite           = [True, False, False],
        rank               = rank,
        world_size         = world_size,
        is_distributed     = is_distributed,
        samples_validation = samples_validation,
        seed               = optimizer_step,
        path               = copy_days(cache, local_rank, is_distributed),
        dates              = dates,
        dates_validation   = config_training.get("dates_validation"),
        standardization    = model.standardization,
    )

    # The network is compiled at its first batch, except with patches of 1, whose compiled attention crashes
    if compile_model:
        model.backbone.compile()
    model_loss = LossModule(model, weighting)
    ema_loss   = LossModule(ema.module)

    # Masks and meshes are identical on every process, so they are not broadcast
    if is_distributed:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        model_loss = DDP(model_loss, broadcast_buffers=False, gradient_as_bucket_view=True, **ddp_kwargs)

    # Setting up training tools
    optimizer = SOAP(
        list(model.parameters()) + ([] if weighting is None else list(weighting.parameters())),
        lr=lr_peak,
        max_precond_size=1024,
    )

    if lr_schedule == "inverse_sqrt":
        scheduler = warmup_inverse_sqrt(
            optimizer       = optimizer,
            lr_start        = lr_start,
            lr_peak         = lr_peak,
            warmup_steps    = warmup_steps,
            reference_steps = lr_reference,
        )
    else:
        scheduler = warmup_cosine_decay(
            optimizer    = optimizer,
            lr_start     = lr_start,
            lr_peak      = lr_peak,
            lr_end       = lr_end,
            warmup_steps = warmup_steps,
            total_steps  = steps_update,
        )

    # The learning rate schedule and the moments of the optimizer come back with a state, not with the weights alone
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    # GPUs without fast bfloat16 (T4) run in float16, whose small gradients must be scaled to stay representable
    scaler = torch.amp.GradScaler(device.type, enabled=precision == torch.float16)

    loss_accumulator         = 0.0
    loss_logging_accumulator = 0.0
    loss_plain_accumulator   = 0.0
    loss_plain_logging       = 0.0
    loss_training_window     = 0.0
    updates_training_window  = 0
    gradient_norm            = float("inf")
    samples_seen             = 0   if state is None else state["samples_seen"]
    losses_validation        = []  if state is None else state["losses_validation"]
    loss_validation_best     = float("inf") if state is None else state["loss_validation_best"]
    times_validation         = noise_time(model.schedule, torch.tensor(SIGMAS_VALIDATION, device=device))

    # A fraction of the training noise levels can be drawn in the range where the structures form, the others over
    # the whole schedule, so that the high noise levels the sampling starts from are not forgotten
    sigma_train = config_training.get("sigma_train")
    fraction    = config_training.get("sigma_train_fraction", 1.0)
    times_train = None if sigma_train is None else noise_time(model.schedule, torch.tensor(sigma_train, device=device))

    # Waiting for processes to be ready
    if is_distributed:
        dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)

    for step, batch in enumerate(dataloader_training):

        # Forward pass and loss
        t = None
        if times_train is not None:
            t = times_train[0] + (times_train[1] - times_train[0]) * torch.rand(batch_size_per_gpu, device=device)
            t = torch.where(torch.rand_like(t) < fraction, t, torch.rand_like(t))
        elif noise_distribution != "uniform":
            t = sample_time(model.schedule, batch_size_per_gpu, noise_distribution, noise_mu, noise_scale, device)
        loss = forward_loss(model_loss, batch, weights, device, precision, t)
        samples_seen += samples_per_step
        loss_plain_accumulator += (model_loss.module if is_distributed else model_loss).loss_plain.item() / steps_gradient_accumulation

        # Gradient accumulation
        loss              = loss / steps_gradient_accumulation
        loss_accumulator += loss.item()

        # Only sync gradients on last accumulation step
        is_last_accumulation_step = ((step + 1) % steps_gradient_accumulation == 0)

        if is_distributed and not is_last_accumulation_step:
            with model_loss.no_sync():
                scaler.scale(loss).backward()
        else:
            scaler.scale(loss).backward()

        # Cleaning up memory
        del batch, loss

        if not is_last_accumulation_step:
            continue

        # Optimization step
        gradient_norm             = safe_gradient_step(optimizer=optimizer, grad_clip=1.0, scaler=scaler if scaler.is_enabled() else None)
        loss_logging_accumulator += loss_accumulator
        loss_plain_logging       += loss_plain_accumulator
        loss_training_window     += loss_plain_accumulator
        loss_plain_accumulator    = 0.0
        updates_training_window  += 1
        loss_step                 = loss_accumulator
        loss_accumulator          = 0.0
        optimizer_step           += 1
        scheduler.step()
        ema.update_parameters(model)

        # Logging to console if not using WandB
        if config_wandb["mode"] == "disabled":
            print(f"Step {optimizer_step:6d} | Loss: {loss_step:.4f} | γ: {scheduler.get_last_lr()[0]:.6f} | ∇: {gradient_norm:.4f}", flush=True)

        # Logging results, averaged over the logging window and the processes
        if optimizer_step % steps_logging == 0:
            loss_mean                = loss_logging_accumulator / steps_logging
            loss_plain_mean          = loss_plain_logging / steps_logging
            loss_logging_accumulator = 0.0
            loss_plain_logging       = 0.0

            if is_distributed:
                loss_mean       = reduce_mean(loss_mean, device)
                loss_plain_mean = reduce_mean(loss_plain_mean, device)

            if rank == 0 and optimizer_step > update_logged:
                wandb.log({
                    "Training/Loss"              : loss_mean,
                    "Training/Loss (Plain)"      : loss_plain_mean,
                    "Informations/Steps Update"  : optimizer_step,
                    "Informations/Samples Seen"  : samples_seen,
                    "Informations/Gradient Norm" : gradient_norm,
                    "Informations/Learning Rate" : scheduler.get_last_lr()[0],
                })

        # Validation of the averaged weights, on the same days and with the same noise each time
        stop = False
        if optimizer_step % steps_validation == 0:
            losses = torch.zeros(len(SIGMAS_VALIDATION), device=device)
            with torch.no_grad(), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.manual_seed(rank)
                for batch in dataloader_validation:
                    for i, t in enumerate(times_validation):
                        t = t.expand(len(batch[0]))
                        losses[i] += forward_loss(ema_loss, batch, weights, device, precision, t) / len(dataloader_validation)

            losses          = [reduce_mean(l.item(), device) if is_distributed else l.item() for l in losses]

            # The third loader reads training days, on which the average is measured as on the validation days, so
            # that both losses are drawn from the same noise levels
            loss_check = None
            if dataloader_check is not None:
                checks = torch.zeros(len(SIGMAS_VALIDATION), device=device)
                with torch.no_grad(), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    torch.manual_seed(rank)
                    for batch in dataloader_check:
                        for i, t in enumerate(times_validation):
                            t = t.expand(len(batch[0]))
                            checks[i] += forward_loss(ema_loss, batch, weights, device, precision, t) / len(dataloader_check)
                checks     = [reduce_mean(l.item(), device) if is_distributed else l.item() for l in checks]
                loss_check = sum(checks) / len(checks)
            loss_validation = sum(losses) / len(losses)
            losses_validation.append(loss_validation)

            # The training loss of one batch is noisy, the mean since the last validation is what gets logged, without
            # the learned weighting so that it measures the same error as the validation
            loss_training           = loss_training_window / updates_training_window
            loss_training_window    = 0.0
            updates_training_window = 0

            if rank == 0:
                # The learned log-variance of the error shows which noise levels the network still learns
                weighting_logs = {}
                if weighting is not None:
                    with torch.no_grad():
                        u = weighting(torch.log(torch.tensor(SIGMAS_VALIDATION, device=device))).tolist()
                    weighting_logs = {f"Weighting/u (σ={s:.0e})": v for s, v in zip(SIGMAS_VALIDATION, u, strict=True)}

                # A job can stop during a validation, after logging the training loss of this same update
                if optimizer_step >= update_logged:
                    wandb.log({
                        "Validation/Loss"           : loss_validation,
                        "Training/Loss (Window)"    : loss_training,
                        "Informations/Steps Update" : optimizer_step,
                    } | {f"Validation/Loss (σ={s:.0e})": l for s, l in zip(SIGMAS_VALIDATION, losses, strict=True)} | weighting_logs
                      | ({} if loss_check is None else {"Training/Loss (Validation σ)": loss_check}))

                if saving and loss_validation < loss_validation_best:
                    save(ema.module, config, run_path / "best-validation")

            loss_validation_best = min(loss_validation_best, loss_validation)

            # Every process reads the same reduced losses, so that they all stop at the same update
            stop = stopping_window is not None and has_stagnated(losses_validation, stopping_window, stopping_threshold)

        # Everything needed to resume from this exact update, also written at the very end to continue a finished run
        is_last = stop or optimizer_step == steps_update

        # The snapshots of the power averages are kept, an average of any width being a combination of them
        if saving and rank == 0 and ema_profile == "power" and (optimizer_step % steps_snapshot == 0 or is_last):
            for std, average in zip(ema.stds, ema.averages, strict=True):
                save(average, config, run_path / "snapshots" / f"{optimizer_step:08d}-{std:.3f}")

        if saving and rank == 0 and (optimizer_step % steps_checkpoint == 0 or is_last):
            save(model, config, run_path / "last")
            save(ema.module, config, run_path / "ema")
            save_state(state_path, {
                "optimizer_step"       : optimizer_step,
                "samples_seen"         : samples_seen,
                "optimizer"            : optimizer.state_dict(),
                "scheduler"            : scheduler.state_dict(),
                "ema"                  : ema.state_dict(),
                "weighting"            : None if weighting is None else weighting.state_dict(),
                "losses_validation"    : losses_validation,
                "loss_validation_best" : loss_validation_best,
            })

        if stop:
            if rank == 0:
                wandb.log({"Informations/Stopped Early": 1, "Informations/Steps Update": optimizer_step})
            break

    # Closing run
    wandb.finish()
    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Launch the training of the diffusion prior.")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to the .yml configuration of the prior, e.g. configs/train.yml.",
    )

    parser.add_argument(
        "--backend",
        "-b",
        type=str,
        default="slurm",
        choices=["slurm", "async"],
        help="Computation backend, 'slurm' for cluster-based scheduling and 'async' for local execution.",
    )

    args    = parser.parse_args()
    configs = load_configuration(args.config)

    def train(i: int = 0) -> None:
        r"""Train the prior of the i-th configuration.

        Arguments:
            i : Index of the configuration.
        """

        training(
            config_state    = configs[i]["State"],
            config_training = configs[i]["Training"],
            config_model    = configs[i]["Model"],
            config_wandb    = configs[i]["WandB"],
            config_cluster  = configs[i]["Cluster"],
        )

    if args.backend == "async":
        for i in range(len(configs)):
            train(i)
    else:
        schedule_training(
            train,
            name           = "POS-PRIOR",
            config_cluster = configs[0]["Cluster"],
            modules        = [poseidon],
            array          = len(configs),
        )
