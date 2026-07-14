# molaris-train

An architecture-agnostic `Trainer`. It builds its data loader from
`model.featurizer` and dispatches to a task-module (regression / classification /
generation) chosen by `model.task`, so a new backbone needs zero trainer
changes. Callbacks handle early stopping, checkpointing, and tracking; runs are
resumable.
