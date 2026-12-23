# robotics-policy-components Specification

## Purpose

Researchers can train native policies and compose private action experts from reusable layers through the same local experiment lifecycle.

## Requirements

### Requirement: Native and composed policies share the standard lifecycle
The system SHALL support a native pretrained policy, selective native expert adaptation and a compatible pretrained representation feeding a new head. The public install SHALL work without private models, weights or recipes.

#### Scenario: Adapt a pretrained policy
- **WHEN** an author freezes a compatible pretrained representation and trains a fresh head
- **THEN** the selected head changes, frozen state remains unchanged and the exported actor works without training targets, recordings or teacher access
- **AND** an unsupported extraction boundary fails before training with a supported alternative where available

### Requirement: Three independently trainable action heads
Private regression, diffusion and flow-matching heads SHALL each support masked training, conditional inference, checkpoint continuation and standalone export on the same compatible features. Each SHALL generate individual actions and action chunks.

#### Scenario: Controlled head comparison
- **WHEN** each head fits a common recording with identical preprocessing, split, horizon and exposure
- **THEN** each demonstrates finite gradients, intended parameter updates, a bounded overfit test and seeded inference parity after reload
- **AND** modifying only padded targets leaves valid losses and predictions unchanged under matched randomness

#### Scenario: Sampling and scheduling
- **WHEN** a diffusion or flow-matching actor is restored
- **THEN** the saved schedule or integration settings reproduce seeded output, the runtime applies the requested stride once and changing prompts or resetting one environment leaves no stale commands there

### Requirement: Selective component training and transfer
Local users SHALL be able to inspect, freeze, train and transfer named compatible groups independently from actor packaging.

#### Scenario: Transfer only a backbone
- **WHEN** a target robot has a different projection and receives compatible backbone weights
- **THEN** selected tensors match the source, excluded state retains its declared initialization and reports account for parameters, tied weights, buffers and frozen state
- **AND** missing keys, unknown groups, conflicting selections and incompatible meanings fail before mutation
