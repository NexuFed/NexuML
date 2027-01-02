# Benchmark single-task and multi-task manipulation in Isaac Lab

## Why

The reconstructed SO-101 SmolVLA reference achieved 27 placements in 80 development trials. A fixed-layout fit placed 5/8 on its training layout and 0/8 on another. Lower recorded action loss did not reliably predict better control. A standardized second robot, upstream controls and matched training budgets can distinguish data coverage, controller, perception and optimization problems before we invest in federation.

We also need to know whether sharing a policy across tasks helps it follow instructions, generalize to unseen objects and learn new skills without losing existing ones. Separate task diversity from data volume and scene diversity.

## What Changes

- Qualify experimental Isaac Lab 3.1 MDP2 per-episode task selection and heterogeneous Franka scenes in isolation. Keep existing Isaac workflows operational.
- Reuse the [shared task catalog](../unify-robotics-imitation-and-world-action-workflows/proposal.md) for online scheduling, recorded sampling, curriculum learning and per-task reporting. Compare independent and shared policies, including LaWAM where compatible.
- Start Lightwheel-LIBERO demonstration training and RoboLab evaluation alongside the Franka controls. Extend to Lightwheel-RoboCasa and measure held-out transfer, adaptation and forgetting.
- Establish Franka reach, lift, pick-and-place and stacking references with native Isaac Lab semantics. Extend to drawer interaction and Factory assembly.
- Qualify existing PPO, TD3 and SAC learners and record verified teachers alongside scripted experts, Isaac Lab Mimic, corrections and imported demonstrations.
- Reproduce NVIDIA's stacking workflow and upstream visual baselines. Compare state cloning, ACT, SmolVLA and NexuWAM in live simulation.
- Measure dataset size, layout diversity, recovery and teacher effects independently. Retest the useful findings on SO-101.
- Add G1 Factory dataset, training and closed-loop references. Reproduce one successful workflow on another machine.

## Capabilities

### New Capabilities

- `isaac-manipulation-benchmarks` — Run comparable simulation-only training and evaluation across teacher sources, policies and robots.

### Modified Capabilities

None. Compose existing robotics contracts and preserve current commands, datasets, checkpoints and task semantics.

## Impact

This single NexuML change coordinates NexuML and NexuLibrary on `rg/train-composable-nexuwam`. Reuse the active [NexuWAM](../train-composable-nexuwam/proposal.md), [grounding](../diagnose-and-improve-so101-visual-grounding/proposal.md) and [collection](../scale-so101-demonstration-generation/proposal.md) work. Reference compatible evidence and keep their experiments and reserved splits intact.

NexuML owns reusable runtime, training, data and evaluation behavior. NexuLibrary owns robot bindings, benchmark dependencies, private models, teachers, task definitions and runnable recipes. Keep optional simulators out of the base install. No NexuFL, physical actuation, public release or new training service. Direct RL tuning of generative action chunks is separate work.

## Follow-on roadmap

After the Isaac references, qualify native MuJoCo Meta-World for scripted collection and online RL, then original MuJoCo LIBERO for independent demonstration training and evaluation. Reuse the catalog, splits and metrics. Keep those implementations in the next phase outside this change. Report Lightwheel ports separately from the original suites. Defer BEHAVIOR-1K and IsaacLabEvalTasks.
