# SafetyCopilot

Core-code snapshot of the risk-oriented inference-time safety layer described in the SafetyCopilot paper.

This repository is intentionally limited while the original paper-era project is being recovered. It contains the restored implementation for:

- critical-agent and behavior-risk analysis;
- CEM-based adversarial trajectory data extraction;
- behavior-conditioned diffusion training and rollout;
- deterministic emergency-braking rollout;
- trajectory pre-evaluation, MPC replanning, and final PDMS evaluation;
- the 97-scenario braking and cut-in risk subset; and
- the WoTE evaluation and Challenger training entrypoints.

Tracked source copies of NAVSIM and nuPlan are included so the restored integration can be inspected in context. Their upstream tests, documentation, and license files are retained as part of those copies.

Datasets, checkpoints, experiment outputs, internal recovery notes, and SafetyCopilot recovery-test artifacts are intentionally not included.

SafetyCopilot builds on [NAVSIM](https://github.com/autonomousvision/navsim) and uses [WoTE](https://arxiv.org/abs/2504.01941) as one of its base planning agents. The retained `WoTE` identifiers refer to that base agent; `SafetyCopilot` is the safety-layer project name.

This snapshot is not yet a complete reproducibility release. A full release will follow after the remaining paper-era assets and experiments are restored and validated.
