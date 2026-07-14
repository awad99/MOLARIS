# molaris-models

The backend-agnostic model layer: a `Model` ABC, a `Featurizer` protocol, and a
`ModelRegistry`. `FingerprintMLP` (torch, deep-ensemble uncertainty) and
`RandomForestQSAR` (sklearn, deliberately non-torch) are the reference backends;
graph/token/3D architectures plug in behind the featurizer seam by config alone.
