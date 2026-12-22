# Single-learner replay qualification

Shared workspace runtime, Gymnasium Pendulum-v1, training seed 0, CPU,
one thread, 8,192 frames, 64 frames/batch, 1,024 random frames and 7,168
updates. Deterministic return on fresh seeds 9000–9004 averaged −1,212.69
before training, −192.64 after TD3 and −171.94 after SAC. Each episode
reached the native 200-step time limit. One seed demonstrates learning;
it does not rank methods or establish manipulation quality.

`tests/core/test_off_policy.py` covers seeded exploration, independent
twin targets, terminal versus truncated TD targets, delayed updates,
temperature learning, bounded replay across resume and exact exported
actor parity. Existing Isaac runtime reset/terminal selection: 34 passed.
NexuLibrary `df9b993` records the CUDA PhysX 4,096 → 8,192 frame runs
and optimizer counts. Resume restores populated transitions in age order
but does not resume a live simulator or the exact random stream.

Ray Train on an existing local cluster, one CPU worker, direct collection,
strategy `auto`, 1,088 frames: TD3 96 optimizer steps; SAC 192. Initial
single-rank DDP failed on unused gradients at warm-up; typed Ray DDP
strategy was rejected by RL validation. The final placement uses ordinary
single-learner Lightning inside the Ray worker. Multi-rank replay is
rejected. No multi-node or remote GPU claim.
