<div align="center">

<img alt="NexuML" src="https://www.nexufed.ai/assets/logo-long-Ceach6Dp.png" width="800px" style="max-width: 100%;">

<br/>

<img alt="Python" src="https://img.shields.io/badge/python-blue?style=flat-square&logo=python">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-compatible-ee4c2c?style=flat-square&logo=pytorch&logoColor=white">
<a href="https://pypi.org/project/nexuml/"><img alt="PyPI" src="https://img.shields.io/badge/PyPI-nexuml-blue?style=flat-square&logo=pypi"></a>
<a href="https://github.com/NexuFed/NexuML/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/NexuFed/NexuML/ci.yml?branch=main&style=flat-square&label=CI"></a>
<a href="https://github.com/NexuFed/NexuML/actions/workflows/release.yml"><img alt="Release" src="https://img.shields.io/github/actions/workflow/status/NexuFed/NexuML/release.yml?style=flat-square&label=release"></a>

<br/>
<br/>

**Composable ML pipelines for reproducible experiments.**

NexuML is a modular PyTorch framework for building machine-learning systems from reusable, typed components connected through explicit TensorDict keys. A `ScenarioSpec` describes data, model pipelines, training, evaluation, logging, export, and execution in one place and can be persisted as validated YAML.

[Documentation](https://nexufed.github.io/NexuML/) · [Hands-on tutorials](https://github.com/NexuFed/NexuMLTutorial) · [PyPI](https://pypi.org/project/nexuml/)

</div>

## Why NexuML?

ML projects often start as a clean notebook and gradually collect project-specific dataset code, model wiring, training loops, evaluation scripts, and export logic. Copying a project template improves the folder structure, but it still duplicates implementations and makes experiments harder to reproduce or extend.

NexuML separates **reusable implementations** from **experiment composition**. Datasets, model blocks, evaluation algorithms, and loader backends can live in libraries; scenarios assemble those pieces into explicit pipelines without reimplementing the training lifecycle for every project.

## Core ideas

- **Typed component definitions** — Python scenarios construct concrete Pydantic definitions directly; stable registry identities are used for discovery and persisted YAML.
- **TensorDict pipelines** — named tensors flow through ordered stages using explicit `keys_in` and `keys_out` contracts.
- **Declarative scenarios** — `ScenarioSpec` composes data, pipeline, training, evaluation, logging, checkpoint, export, and execution configuration.
- **One Lightning lifecycle** — PyTorch Lightning owns the training loop; local and Ray execution reuse the same NexuML session semantics.
- **Pluggable data paths** — PyTorch, NVIDIA DALI, and tensor-shard loaders plus dataset export to NumPy, mmap, Torch, TensorDict memmap, WebDataset, and tensor shards.
- **Post-training evaluation** — typed evaluation definitions materialize stateful algorithms while fitted pipeline layers can perform post-train processing before test.
- **Portable model artifacts** — export a compiled pipeline with weights, resolved configuration, metadata, and dependency information.
- **CLI workflow** — inspect registries and backends, resolve scenarios, build pipelines, train, tune, export datasets, and package models.

## Install

Create or activate your project's Python environment, then install the framework with the reusable base library:

```bash
pip install "nexuml[library]"
```

Install only the framework and CLI when you want to provide all components yourself:

```bash
pip install nexuml
```

NVIDIA DALI, Ray, tracking, tuning, S3, and export integrations are optional. See the [installation guide](https://nexufed.github.io/NexuML/latest/start/install/) before adding platform-specific extras.

## Container image

For the complete Linux AMD64 development and training image, see [container installation](https://nexufed.github.io/NexuML/latest/start/install/#container-image) for tag selection and GPU host requirements.

## First look

With the base library installed, inspect a real scenario without starting a training job:

```bash
nexuml registry list scenarios
nexuml resolve synthetic-linear-ae-reconstruction --output configs/first-run.yaml
nexuml build configs/first-run.yaml
```

This resolves a Python recipe to reproducible configuration and builds a validated TensorDict pipeline without a dataset download. The [CPU walkthrough in development docs](https://nexufed.github.io/NexuML/dev/start/first-run/) adds one training epoch. The site home continues to select the latest stable release; historical releases keep their original documentation.

## Learn by building

The [NexuML Tutorial repository](https://github.com/NexuFed/NexuMLTutorial) is the home for complete hands-on projects. It builds an external NexuML library from scratch rather than hiding the framework behind finished built-in components.

The learning path starts with MNIST library basics, then adds file-backed Speech Commands audio with native DALI loading and demonstrates pipeline composition by swapping a CNN encoder for a Transformer while reusing the rest of the system.

For simulated SO-101 joint reach and pick and place, see
`configs/robotics/so101_joint_reach/README.md` and
`configs/robotics/so101_pick_place/README.md` in
[NexuLibrary](https://github.com/NexuFed/NexuLibrary) (internal).

## Documentation

- **[Start here](https://nexufed.github.io/NexuML/latest/start/)** — install NexuML and inspect your first scenario.
- **[Use NexuML](https://nexufed.github.io/NexuML/latest/how-to/)** — train, tune, export, and extend a pipeline.
- **[Understand NexuML](https://nexufed.github.io/NexuML/latest/explanation/architecture/)** — architecture, data flow, definitions, and discovery.
- **[Reference](https://nexufed.github.io/NexuML/latest/reference/)** — CLI, configuration, integrations, and Python API.

[Studio in development docs](https://nexufed.github.io/NexuML/dev/studio/) and
[tutorials](https://nexufed.github.io/NexuML/latest/tutorials/) remain available.
The [global changelog](https://nexufed.github.io/NexuML/changelog/) publishes reviewed updates from main independently of release snapshots.

Contributing to the site? Use the isolated [Starlight/MDX setup and checks](docs/README.md).

## Extending NexuML

External libraries can provide their own typed layers, data sources, evaluation algorithms, loader backends, and scenarios through the `nexuml.libraries` entry-point group or a local library root. See [Build a custom library](https://nexufed.github.io/NexuML/latest/how-to/custom-library/) for the package structure and component contracts.
