# Versioned LeRobot episode views

`LeRobotDataSource.split_episodes` declares the local scope. An optional
`LeRobotEpisodeView(version=1, source_revision=..., split=..., episodes=...)`
selects whole episodes from one approved split before the reader constructs any
windows. Use `source.metadata_revision()` when preparing the local approval. It
binds the repository ID, existing split assignment, and the LeRobot info, task,
and per-episode metadata files. Feature and video content integrity remains the
source's responsibility.

The local v3 tests use episodes with 2, 3 and 5 frames. They reject a held-out
ID and a stale revision before opening a frame reader, preserve the two eligible
training tasks, and verify an action window at the first episode's last frame
is padded rather than crossing into the second episode. A separate fixture
changes held-out observations and actions by 100. Its metadata revision changes,
but a new approved training view produces exactly the same normalization
statistics and tensors.

Set `LoaderSpec.episode_sampling=EpisodeSamplingSpec(unit="episode", weights=...,
draws=..., seed=..., replacement="with")` in the installed recipe. The loader
applies the same seeded schedule each epoch. Exact task quotas use largest
remainders with task names as the tie-breaker. `unit="window"` draws individual
eligible windows instead of visiting all windows of a drawn episode. With
`replacement="without"` the default shortfall policy rejects an infeasible
quota. `shortfall="allow"` retains only available draws without redistribution.
Only the training loader samples; validation and test preserve their assigned
splits and order. The entire eligible training cohort remains the basis for
normalization.

For weighted bounded fits, `train_windows` and `episodes` report eligible
training units, while `metrics.consumed_windows` and `metrics.optimizer_steps`
report actual work. The sampling receipt reports the requested and scheduled
draws per epoch and the completed/partial draws and window visits per task across
the fit. A step budget can interrupt an episode draw. On a window schedule,
completed draws count windows. The receipt contains aggregate counts and an
opaque schedule digest; the actual positions stay within the local learner.

Fixture evidence: equal weights on the unequal (3- and 5-window) training
episodes produced 6/5 windows with episode draws and 2/1 windows with window
draws. A two-step bounded fit over a repeated 4-window episode consumed 6
observed windows, one complete and one partial draw; a two-epoch fit consumed
16 windows, four complete draws, and took six optimizer steps. Neither visited
the zero-weight task. Named trainables still govern the local optimizer; the
returned state contains all approved tensors. Wire-level subset exchange is a
separate capability. These tests do not qualify SO-101 demonstrations.

The native ACT test decoded local LeRobot v3 video and executed one optimizer
step over two selected training windows. An altered normalization buffer
was rejected against the installed recipe. The approved fit changed only the
named action-head weight, and all other tensors, including normalization buffers,
were bitwise unchanged. A new policy runtime loaded the complete result and
produced a finite action on the held-out episode without fitting again.

`LeRobotACT(action_head_lora=ACTActionHeadLoRA(rank=1, alpha=2.0))` adds a
zero-initialized low-rank residual at the action projection. The recipe
identifies that insertion point and includes the rank and scale in the
existing architecture digest. The video fixture verified adapter-only
updates, a bitwise unchanged frozen state, checkpoint resume, and equal
inference after reload with the recording unavailable. Using the same
tensor shapes with a different scale was rejected under the original
model manifest. This is learner verification with fixture data.

An ACT recipe can supply approved `normalization_stats` from the frozen
base. Use keys such as `observation.state.mean` and `action.std`, with
flattened values in feature order (one value per channel for an image).
The approved statistics bind the recipe and stay constant as private
episode grants change. Omitting them keeps training-cohort normalization.
Two disjoint video fixture views compiled the same bounded model contract;
the ordinary immutable-buffer check still rejected changed normalization.
