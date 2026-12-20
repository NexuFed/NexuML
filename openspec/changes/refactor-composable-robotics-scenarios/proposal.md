## Why

A workstation user can train joint PPO or lift ACT with a short recipe, yet changing tasks for SmolVLA requires a fixed four-instruction cohort, model-specific setup and private comparison scripts. We need to compare specialists and a shared local policy through the same commands before trying distributed training.

## What Changes

- Make the editable Python scenario own the robot, physical task variants, experience, model, learner and evaluation. Keep the existing NexuML compiler and execution lifecycle.
- Share LeRobot policy and Transformers integration across compatible models. Move experiment choices out of model code and remove cross-model imports of private helpers.
- Support local training on any compatible subset with explicit sampling. Allow evaluation on declared tasks absent from the local training data.
- Give operators a consistent path to collect or reuse data, train, resume, export, watch and score. Preserve existing CLI calls, saved policies, checkpoints and historical task identities.
- Verify usability and compatibility separately from task success. Keep blocked models and failed experiments visible.

## Capabilities

### New Capabilities

- `robotics-scenario-authoring` — compose reusable local learning experiments and comparable task subsets.
- `robotics-workstation-workflows` — run those scenarios through the standard CLI and reproduce the results.

### Modified Capabilities

None. These additions complement the active [episodic workflows](../add-episodic-physical-ai-learning-workflows/design.md) and NexuLibrary's `add-so101-multitask-vla`. Their qualification and operator requirements remain open until independently satisfied.

## Impact

NexuML owns the CLI, handoff and reusable public components under `library/`. NexuLibrary owns the companion recipes, private implementations and workstation guide. Keep the public install independent of private code. Check NexuMLTutorial consumers for compatibility. No federation, hardware deployment, new learning algorithm or large qualification campaign is part of this change.
