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
