# NEMESIS Roadmap

## Goal

Improve the game in a way that keeps it playable at every stage while making the Oracle feel smarter, the content feel deeper, and the project easier to maintain.

## Phase 1: Stabilize Core Gameplay

- Define the intended game rules more precisely.
- Decide explicitly whether Oracle win conditions should be lifetime-based or run-based.
- Add end-to-end tests for run progression, Oracle wins, player wins, and offline mode.
- Make scenario selection deterministic in test mode so gameplay behavior is reproducible.
- Add lightweight logging for invalid generated scenarios and Oracle failures.
- Move hard-coded settings into config so thresholds and pacing can be tuned safely.

## Phase 2: Improve the Oracle

- Expand the feature set beyond category, stakes, and pressure.
- Add history-aware signals such as prior choice, streaks, recency bias, and per-category tendencies.
- Separate run-scoped metrics from lifetime metrics.
- Calibrate confidence so the displayed certainty is more meaningful in play.
- Compare the current model to simpler baselines to confirm the ML layer is actually improving predictions.

## Phase 3: Deepen Content and Replayability

- Expand and rebalance the scenario library across all categories.
- Add scenario metadata such as theme, tone, and consequence type.
- Introduce callback or branching scenarios that reflect earlier player decisions.
- Improve generated-scenario guidance so LLM output matches the tone and quality of hand-authored content.
- Add pacing rules so repeated categories and emotional beats feel intentional rather than random.

## Phase 4: Product Polish

- Add a stronger run summary that highlights behavioral patterns, not just numeric stats.
- Add profile management commands such as reset, export, and inspect.
- Package the project more cleanly with a README, setup instructions, and pinned dependency guidance.
- Add CLI or config-based controls for model choice, typing speed, and data directory.
- Prepare the project for a first public release once gameplay and content are stable.

## Near-Term Priorities

1. Clarify and test the core game rules.
2. Improve the prediction model with history-aware features.
3. Expand the scenario corpus and add better pacing controls.

## Milestones

### v0.2

- Rule cleanup
- Deterministic tests
- Logging
- Externalized config

### v0.3

- Better prediction features
- Run-vs-lifetime tracking
- Confidence calibration

### v0.4

- Major scenario expansion
- Callback scenarios
- Stronger Oracle commentary

### v0.5

- Packaging and docs
- Profile management UX
- Release polish
