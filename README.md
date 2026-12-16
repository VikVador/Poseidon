<img src="assets/banner.svg" width="100%">

<hr>
<p  align="center">
<b  style="font-size:1vw;">The Physical Limit of Neural Hypoxia Detection in the Black Sea from Satellite Observations</b>
</p>
<hr>

Coastal hypoxia (O2 < 63 [mmol/m^3]) threatens ocean health worldwide. Bottom oxygen consumed by respiration cannot be renewed, making monitoring essential to protect vulnerable marine ecosystems and reduce biodiversity loss. Despite the growing availability of Black Sea satellite observations, no operational system currently exploits them to directly infer the oxygen state in real time. This can be framed as a Bayesian inverse problem relating surface observations to the complete Black Sea states. Here, we solve it using a deep generative neural network trained on numerical model outputs, providing a tractable approximation of the true posterior distribution of sea states. We find that accurate state estimation is limited to the mixing layer, because its homogeneity makes surface conditions representative of subsurface states. During summer, we detect 38\% of all hypoxic events shelf-wide with a precision of 47\%. Improving results will likely require longer assimilation windows or additional observations.

<a href="https://doi.org/10.5281/zenodo.19628324"><img src="https://zenodo.org/badge/724998410.svg" alt="DOI"></a>
<hr>
<p  align="center">
<b  style="font-size:1vw;">Installation</b>
</p>
<hr>

The code lives in [poseidon](poseidon):

- [data](poseidon/data): the northwestern shelf (128 × 256 × 32), its four ocean variables and the sea surface height, with the land/sea mask of the paper, and the values outside their physical bounds as missing;
- [model](poseidon/model): the denoiser, a U-ViT of [azula](https://github.com/probabilists/azula) predicting the clean state, with a convolutional head, and its start from the weights of a smaller one;
- [observation](poseidon/observation): the idealized satellite observing the surface at the resolution of the Level-3 products;
- [diagnostics](poseidon/diagnostics): generation from the prior and the posterior (MMPS), metrics with [albus](https://github.com/VikVador/albus), and figures.

The experiments are launched with the scripts of [shell](shell): [preprocessing](scripts/run_dataset.py) of the data, [training](experiments/prior/train.py) of the prior and [diagnostics](experiments/prior/diagnostics.py) of its samples, and [posterior sampling](experiments/posterior/diagnostics.py) given observations.

To set-up everything, it is necessary to have access to a [Slurm](https://slurm.schedmd.com) cluster, to login to a [Weights & Biases](https://wandb.ai) account and to install the [poseidon](poseidon) module as a package. First, create a new Python environment, for example with [conda](https://docs.conda.io).

```
conda create -n poseidon python=3.11
conda activate poseidon
```

Then, install the [poseidon](poseidon) module as an [editable](https://pip.pypa.io/en/latest/topics/local-project-installs) package with its dependencies.

```
pip install --editable .[all] --extra-index-url https://download.pytorch.org/whl/cu124
```

Optionally, we provide [pre-commit hooks](pre-commit.yml) to automatically detect code issues.

```
pre-commit install --config pre-commit.yml
```
