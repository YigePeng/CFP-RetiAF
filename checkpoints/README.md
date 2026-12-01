# Checkpoints

Download `RetiAF-checkpoint.zip` and `Hybrid_RetiAF-checkpoint.zip` from the repository [Releases](https://github.com/YigePeng/CFP-RetiAF/releases) page. Extract the files under `checkpoints/` or pass their paths to `infer.py`.

- `retiaf_checkpoint-best.pth` contains the trained image-only RetiAF weights.
- `hybrid_retiaf_checkpoint-best.pth` contains the trained Hybrid_RetiAF weights. Inference uses a retinal image and the corresponding clinical score in the `CHADSVAS` field.

See the [inference instructions](../README.md#inference) for the model arguments and CSV format. Large checkpoint files are ignored by Git.
