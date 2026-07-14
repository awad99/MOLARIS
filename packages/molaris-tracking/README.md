# molaris-tracking

Experiment tracking and model registry. Every run captures params, metrics,
artifacts, seed, git commit, config snapshot, and input-data hashes (N-3). The
`FileBackend` stores runs as JSON with content-addressed artifacts; an
`MLflowBackend` seam is left for later behind the same contract.
