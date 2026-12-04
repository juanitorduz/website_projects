# Website Projects

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Open in Visual Studio Code](https://img.shields.io/static/v1?logo=visualstudiocode&label=&message=Open%20in%20Visual%20Studio%20Code&labelColor=2c2c32&color=007acc&logoColor=007acc)](https://open.vscode.dev/juanitorduz/website_projects) [![GitHub stars](https://img.shields.io/github/stars/juanitorduz/website_projects.svg)](https://github.com/juanitorduz/website_projects/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/juanitorduz/website_projects.svg?color=blue)](https://github.com/juanitorduz/website_projects/network)

![Build](https://github.com/juanitorduz/website_projects/workflows/ci/badge.svg)


This repository contains the code of the notebooks presented on my website [https://juanitorduz.github.io](https://juanitorduz.github.io).

- Feel free to share and use the code.

- If you find a mistake or typo please let me know (ideally report as an issue or open a [pull request](https://help.github.com/en/articles/about-pull-requests)).

- Comments and suggestions are always welcome.

---

### Local Development

We use [pixi](https://github.com/prefix-dev/pixi), see [It's time to try out pixi!](https://ericmjl.github.io/blog/2024/8/16/its-time-to-try-out-pixi/) to get started.

```bash
pixi shell
```

### Run a Notebook on Modal

We run the GPU notebook [`Python/fresh_retail_stockout_gpu_50k.ipynb`](Python/fresh_retail_stockout_gpu_50k.ipynb) on [Modal](https://modal.com) with the [runbook](https://github.com/tsilva/runbook) CLI. The `modal` package is part of the pixi environment. First, install `runbook` with [uv](https://docs.astral.sh/uv/) and log in to Modal (once):

```bash
uv tool install git+https://github.com/tsilva/runbook
pixi run modal setup
```

Then run the notebook:

```bash
runbook Python/fresh_retail_stockout_gpu_50k.ipynb --output Python/runs/fresh_retail_stockout_gpu_50k.ipynb
```

- **Requirements**: runbook reads the hardware and the packages from the companion file [`Python/fresh_retail_stockout_gpu_50k.ipynb.yaml`](Python/fresh_retail_stockout_gpu_50k.ipynb.yaml): one B200 GPU, $64$ CPU cores, $512$ GiB of RAM, the `python:3.14-slim` image and the pinned pip packages. A command line flag overrides the file, for example `--gpu H100`. Add `--dry-run` to check the setup without running the notebook.
- **Data**: The notebook downloads its data from the Hugging Face Hub inside the container, so runbook does not need to upload local files.
- **Outputs**: runbook writes the live outputs to `Python/runs/fresh_retail_stockout_gpu_50k.running.ipynb` and the executed notebook to `Python/runs/fresh_retail_stockout_gpu_50k.finished.ipynb`.
- **Run time**: The run takes between $6$ and $11$ minutes once Modal has cached the image. The first image build adds about $2.5$ minutes.
- **Memory**: With $50{,}000$ series, the host RAM limits the run, not the GPU. The posterior draws and the predictive arrays stay in host memory.

### Remarks

> [!NOTE]
> The [`nutpie`](https://github.com/pymc-devs/nutpie) package requires [`cargo`](https://doc.rust-lang.org/cargo/index.html), a rust package manager. For installation instructions, see [here](https://doc.rust-lang.org/cargo/getting-started/installation.html).

> [!IMPORTANT]
> We need to set the environment variable
> ```bash
> XLA_FLAGS=--xla_cpu_use_thunk_runtime=false
> ```
> to run the code because of a bug in JAX, see [this discussion](https://github.com/jax-ml/jax/discussions/23822#discussioncomment-10728018).
