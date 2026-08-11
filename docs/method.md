# Method: Implementation vs Paper

This document describes how our implementation deviates from the paper
["Uncertainty Comes for Free: Human-in-the-Loop Policies with Diffusion Models"](https://arxiv.org/abs/2503.01876)
(He, Cao, Ciocarlie, 2025). For the robomimic Lift baseline, we chose a
Transformer backbone for faster convergence, a 10-step horizon to reuse the
validated Lift training configuration, and delta actions for stable control
with robosuite 1.5.

---

## Summary of differences

| Aspect | Paper | This implementation | Why |
|--------|-------|---------------------|-----|
| **Backbone** | DP-UNet (CNN) | DP-Transformer | Transformer converges faster on Lift (epoch 150 vs 800+) |
| **Horizon** | 1 | 10 | Horizon=1 requires abs action + special training; h=10 is DP's validated default |
| **Action space** | Absolute (xyz + quat) | Delta (xyz + axis-angle + gripper) | Delta is more stable with robosuite 1.5 OSC; abs has tracking issues |
| **Mode selection** | Not specified | BIC over {1,2,3,4,5} modes | Paper doesn't say how to pick K; BIC is standard |
| **α (intra-mode weight)** | Not specified | 0.1 | Paper mentions α but doesn't give value; 0.1 is our tuned default |
| **Sampling radius** | 5 cm | 5 cm | ✓ same |
| **Sample count** | 100 | 100 | ✓ same |
| **Threshold calibration** | 95% quantile | 95% quantile | ✓ same |

---

## 1. Backbone: DP-Transformer instead of DP-UNet

**Paper**: Uses DP-UNet (the CNN-based diffusion backbone from Chi et al. 2023).

**This implementation**: Uses DP-Transformer (the transformer-based variant,
also from Chi et al. 2023).

**Why**: On robomimic Lift with image observations, DP-Transformer converges
much faster than DP-UNet. In our experiments:
- DP-Transformer reaches `test_mean_score=1.000` by **epoch 150** (~12-18h on A100)
- DP-UNet takes **800+ epochs** to reach the same success rate

The uncertainty estimation method is **backbone-agnostic** — it only requires
a trained noise prediction network `ε_θ(o, a, k)`. Swapping UNet for Transformer
does not change the uncertainty logic.

---

## 2. Horizon: 10 instead of 1

**Paper**: Uses `horizon=1` (the policy predicts one action at a time).

**This implementation**: Uses `horizon=10` (the policy predicts a 10-step action
chunk, and the env executes `n_action_steps=8` of them in a receding-horizon loop).

**Why**: Horizon=1 requires:
1. Absolute action space (so the policy outputs a target pose, not a delta).
2. Special training setup to handle the mismatch between the policy's 1-step
   prediction and the env's multi-step execution.

We chose `horizon=10` because:
- It's the **validated default** in upstream Diffusion Policy for robomimic tasks.
- It works out-of-the-box with delta actions (no controller adapter headaches).
- The uncertainty estimator still works: we sample around the **current end-effector
  position** at each policy invocation, regardless of horizon.

**Impact on uncertainty**: The paper's `horizon=1` setting means the policy is
queried every env step. Our `horizon=10` setting means the policy is queried
every 8 env steps (because `n_action_steps=8`). So our per-chunk uncertainty
corresponds to ~8 env steps, not 1. For threshold calibration and OOD detection,
this is fine — we're still measuring "how confident is the policy at this state?"

---

## 3. Action space: Delta instead of Absolute

**Paper**: Uses absolute actions (target xyz + quaternion).

**This implementation**: Uses delta actions (xyz velocity + axis-angle rotation
delta + gripper command).

**Why**: robosuite 1.5's OSC controller has stability issues with absolute actions
when the target pose jumps sharply from rest. During playback of the robomimic
dataset's recorded absolute actions, we observed ~0.8m tracking error in the first
40 steps. The policy's smooth action chunks don't trigger this in practice, but
we chose delta actions to avoid the risk entirely.

Delta actions are also the **default** in upstream Diffusion Policy's robomimic
configs (`lift_image.yaml`).

**Impact on uncertainty**: The uncertainty estimator samples candidate **positions**
(xyz) around the current end-effector, pairs them with the current orientation
and gripper state, and evaluates `ε_θ(o, a_candidate, k=0)`. Whether the action
is absolute or delta doesn't change the sampling logic — we're still probing
"what if the gripper moved to this nearby point?"

---

## 4. Mode selection: BIC over {1,2,3,4,5}

**Paper**: Fits a GMM to the predicted-noise vectors and uses the number of modes
to compute inter-mode divergence `D(V)`. The paper does not specify how to choose
the number of modes K.

**This implementation**: Fits GMMs with K ∈ {1,2,3,4,5}, picks the best K by
Bayesian Information Criterion (BIC), and uses that GMM's parameters to compute
`D(V) + α·Var_g(V)`.

**Why**: BIC is the standard model-selection criterion for GMMs. It penalizes
overfitting (too many modes) and rewards goodness-of-fit. The paper's method
requires knowing K, but doesn't say how to get it — BIC is the obvious choice.

**Implementation**: See `diffusion_policy/uncertainty/gmm_uncertainty.py:fit_gmm_and_compute_uncertainty()`.

---

## 5. α (intra-mode variance weight): 0.1

**Paper**: Defines the uncertainty metric as `D(V) + α·Var_g(V)`, where `D(V)`
is inter-mode divergence and `Var_g(V)` is the average intra-mode variance.
The paper mentions α but does not give a value.

**This implementation**: Uses `α=0.1` by default (tunable via
`UncertaintyEstimator(..., alpha=0.1)`).

**Why**: We tuned α empirically on robomimic Lift. With α=0.1:
- In-distribution (cube) uncertainty: median ~0.0005, 95% quantile ~0.002
- Out-of-distribution (nut): median ~0.005, 95% quantile ~0.02 (10× higher)

This gives good separation between ID and OOD. Larger α (e.g. 1.0) makes the
metric noisier; smaller α (e.g. 0.01) makes it less sensitive to local variance.

---

## 6. What we kept the same

- **Sampling radius**: 5 cm (0.05 m) around the current end-effector position.
- **Sample count**: 100 candidate actions per uncertainty estimate.
- **Threshold calibration**: 95% quantile of per-step uncertainty over 50
  held-out rollouts.
- **Core idea**: Treat the noise prediction network as a score field, sample
  around the current state, fit a GMM, measure divergence.

---

## References

- He, Cao, Ciocarlie. "Uncertainty Comes for Free: Human-in-the-Loop Policies
  with Diffusion Models." arXiv:2503.01876, 2025.
- Chi et al. "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion."
  IJRR, 2023.
