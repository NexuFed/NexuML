## Why

A local specialist and a shared policy need comparable inputs, action semantics and evaluation. We also need to change the action expert, embodiment or training objective without rebuilding the training workflow or publishing proprietary implementations.

## What Changes

- Make the editable Python scenario own the robot, physical task variants, experience, model, learner and evaluation. Keep the existing NexuML compiler and execution lifecycle.
- Share LeRobot policy and Transformers integration across compatible models. Move experiment choices out of model code and remove cross-model imports of private helpers.
- Support local training on any compatible subset with explicit sampling. Allow evaluation on declared tasks absent from the local training data.
- Give operators a consistent path to collect or reuse data, train, resume, export, watch and score. Preserve existing CLI calls, saved policies, checkpoints and historical task identities.
- Verify usability and compatibility separately from task success. Keep blocked models and failed experiments visible.
- Build private regression, diffusion and flow-matching action heads on ordinary pipeline layers. Use SmolVLA for both native expert adaptation and a pretrained feature path into a custom head.
- Verify explicit physical normalization, embodiment projections, selective fine-tuning, chunking and multi-rate control using SO-101 and deterministic fixtures.
- Train sequentially from compatible checkpoints using normal scenarios. Provide an optional linear invocation of the same training runs.

## Capabilities

### New Capabilities

- `robotics-scenario-authoring` — compose reusable local learning experiments and comparable task subsets.
- `robotics-workstation-workflows` — run those scenarios through the standard CLI and reproduce the results.
- `robotics-policy-components` — train, exchange and export compatible model components within a local experiment.
- `robotics-embodiment-transfer` — validate transferable physical interfaces, control timing and normalization.
- `robotics-training-phases` — run reproducible local training phases with explicit checkpoint transfer.

### Modified Capabilities

None. These additions complement the [episodic workflows](../2026-12-22-add-episodic-physical-ai-learning-workflows/design.md) and NexuLibrary's `add-so101-multitask-vla`. Their qualification and operator requirements remain open until independently satisfied.

## Scope boundary

Finish the framework on SO-101 with live and recorded workflows. Preserve existing models, robot bindings, saved artifacts and prior evidence through regression checks. [Expansion](../../expand-robotics-models-and-embodiments/proposal.md) owns FLUX 3 Action, Cosmos 3 Edge, LeWAM/Cosmo qualification, AlohaMini, Franka, G1 and centralized cross-robot experiments. These are independent of this change’s completion. Existing D9 and human review gates remain in force.

## Impact

NexuML owns the CLI, handoff and reusable public components under `library/`. NexuLibrary owns the companion recipes, private implementations and workstation guide. Keep the public install independent of private code. Check NexuMLTutorial consumers for compatibility. Keep all new concrete models, heads, objectives, assets and research recipes private. Exclude all NexuFL work, physical deployment, foundation pretraining at scale and full qualification campaigns. Bounded real fits and independent simulation scores are required.
