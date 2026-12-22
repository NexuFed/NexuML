# Design

## Context

The active [experience creation spec](../add-episodic-physical-ai-learning-workflows/specs/physical-ai-experience-creation/spec.md) already selects native AutoData for new trajectories and preserves legacy Mimic data. Prior lift evidence does not establish language-conditioned push, placement or stacking coverage.

## Goals / Non-Goals

**Goals** — Make it possible to repeat a cohort, diagnose poor generation yield and use the accepted data in matched local and centralized training.

**Non-goals** — A new generator, a second dataset schema, physical follower control, qualifying a new VLA or implementing NexuFL aggregation.

## Decisions

1. **Extend existing recipes.** Keep `nexuml collect` for raw capture and `nexuml export-dataset` for conversion. Map prior evidence to pending tasks first. Reuse NexuLibrary's `configs/robotics/so101/` and `src/nexulibrary/robotics/data/` for task-specific selectors and bindings. Touch public readers only for demonstrated format gaps. Start with a reproducible lift control and one placement or push task. Track stack separately until its own expert passes.
2. **Check seed integrity before scaling.** Use supported Isaac input and retargeting for operator control of a simulated follower, plus existing scripted, IK or capable policy sources. Capture resets, end-effector and object transforms, camera identity and calibration, physical gripper convention, task text and subtask boundaries. Validate replay against the task's native predicate. An input device may be physical, the controlled arm remains simulated.
3. **Reuse [AutoData](https://github.com/isaac-sim/AutoData).** Check task-specific relative frames, controller compatibility, annotation and transition stitching on a small batch. Keep legacy Isaac Lab Mimic replay. Generate bounded batches using explicit scene and generator seeds. Record accepted, failed, duplicate and rejected trajectories by cause. Report unique starts, timing and path variation, success yield, wall time and storage per success. Reuse the parent plan's 50/200/1000+ stages only where warranted and resourced. Do not rerun equivalent evidence just to hit a count.
4. **Preserve experimental separation.** Assign source families to splits before expansion. Carry parent, recipe, goal, variation and instruction identities through existing metadata. Keep validation, reserved starts and derivatives out of training. Preserve failures for diagnostics. Build identical LeRobot and Lance views, then hand off task-specific local views and a pooled baseline with matched budgets. Confirm instructions survive collation and evaluation includes distinct goals under comparable starts. Require independent language-conditioned behavior before claiming transfer.

## Risks / Trade-offs

- Duplicate or easy scenes inflate throughput → report diversity alongside yield and compare seed-only, inexpensive visual augmentation and generated trajectories under matched training budgets.
- A task lacks a competent seed → record it as unqualified and progress independently on eligible tasks. Never lower the success predicate.

## Migration Plan

Reuse existing captures read-only. Write new cohort outputs to fresh destinations and retain source manifests. Revert by selecting the previous cohort.
