# Establish reliable SO-101 manipulation

## Why

A3 places on 27 of 80 matched development rollouts; all newly trained 500-update SmolVLA and NexuWAM comparators failed their placement screens. Establish which visual imitation recipes actually learn reach, grasp, lift and placement before changing architectures or attempting transfer between robots trained on different skills.

## What Changes

- Reconstruct A3's original supervised recipe and compare observed learning rates, data exposure and physical outcomes with recent fits.
- Provide selectable visual imitation stages from fixed pre-grasp through randomized, language-conditioned placement and recovery, reusing native Isaac task predicates and normal NexuML commands.
- Measure synchronized physical grasp and recovery events, and evaluate whether action-conditioned dynamics beats simple forecasting controls and helps manipulation.
- Qualify separate pick-and-place, stacking and pushing references and a centralized language-conditioned baseline before considering federated skill transfer. Keep the two existing campaign changes and reserved confirmation lanes open and untouched, respectively.

## Capabilities

### New Capabilities

- `so101-manipulation-curriculum`: Development contracts for staged visual manipulation, synchronized diagnosis and matched cross-skill qualification.

### Modified Capabilities

None.

## Impact

NexuLibrary task predicates, scripted collection, diagnostics, evaluation and robotics scenarios; ordinary NexuML training, initialization, resume, export and playback. IKA runs and evidence use the private SeaweedFS campaign directory. No federation, new backbone, or changes to official placement criteria.
