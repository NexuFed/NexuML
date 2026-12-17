# Tasks

## 1. Authorized temporal views

- [x] 1.1 Resolve versioned whole-episode selections before temporal window construction; verify LeRobot split retention, source lineage, unequal lengths, masks and no cross-episode/held-out windows.
- [x] 1.2 Implement explicit weighted task draws by episode and by eligible window. Test deterministic seeds/rounding, zero/invalid weights, missing positive mass and replacement/shortfall rules.
- [x] 1.3 Bind preprocessing statistics to eligible training data; change held-out values in a fixture and verify training statistics and tensors do not change.

## 2. Bounded offline fit

- [x] 2.1 Pass the sampler into the existing fit pipeline; assert actual optimizer steps, window visits, episode counts and stop reason against the observed data stream.
- [x] 2.2 Verify frozen base, processor and named trainables before and after a real offline update, reload the full state and evaluate independently. Document the distinction between local trainable selection and wire-level subset exchange.
- [ ] 2.3 Exercise exclusive and 80/10/10 draws with a small authorized recorded cohort or matching existing evidence. Verify weighted, unweighted and capped behavior, actual exposure, held-out isolation and reload. The two-owner push BC demonstration only needs the exclusive push view. Keep the mixed-view regression separate from the user example. No new visual policy or transfer sweep is required.

## 3. Requalify the common bounded learner

- [ ] 3.1 Migrate offline calls to the generic snapshot API. Verify the same installed scenario runs independently, returns complete numerical state for its declared scope, and reloads for held-out task evaluation. Confirm no transport, delta or federation-specific state is needed.
