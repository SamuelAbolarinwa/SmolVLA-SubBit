# Engineering notes • why start here?

## From a camera frame to motion

For the instruction “pick up the alphabet soup and place it in the basket”, two cameras provide the scene and wrist views. SmolVLA encodes each image into vectors. The connector maps visual features to the width of the text model. The language transformer processes both visual and instruction tokens, plus projected robot state. The action expert uses this context to turn an initial block of noise into a sequence of actions. That iterative process is called flow matching. The released policy uses ten denoising steps. They are distinct from the number of actions subsequently executed.

In each transformer block, attention lets tokens exchange information. A feed-forward network transforms each token’s features. The two branches of a gated feed-forward network form a 2,560-dimensional intermediate vector. A down projection returns it to width 960. That last matrix is our intervention point. It processes visual information too, despite living in the text model. This is why leaving the action expert frozen does not protect the robot from a grounding error.

The pinned LeRobot implementation caches the prefix keys and values for later denoising. At the final language layer, the MLP acts after that layer has built its cache. Its output cannot change later prefix keys because there is no later layer. We exclude index 15. An easy compression result on that layer would be misleading. We also keep the output vocabulary head and token embeddings untouched and account for both in storage.

[SmolVLA paper](https://arxiv.org/abs/2506.01844) · [LeRobot policy](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/modeling_smolvla.py) · [attention and caching](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/smolvlm_with_expert.py)

## What we inherited

The [training configuration](https://huggingface.co/lerobot/smolvla_libero/blob/main/train_config.json) specifies the SmolVLA base, lerobot/libero, batch size 32, 25,000 steps, learning rate 0.0001 and gradient clipping at 1.0. These are recorded settings, not independent confirmation of how many updates finished. The file lists 50 actions per chunk and 50 execution steps. The [released inference configuration](https://huggingface.co/lerobot/smolvla_libero/blob/main/config.json) uses 50 predictions and 10 execution steps. All experiments here use the latter configuration. Replay does not execute actions.

| Component | Stored scalars | Treatment |
|---|---:|---|
| Vision transformer | 86,433,024 | Frozen |
| Connector | 11,796,480 | Frozen |
| Language transformer and token embedding | 204,626,880 | Selected down projections only |
| Vocabulary head | 47,308,800 | Frozen |
| Action expert | 98,245,840 | Frozen |
| Robot and time projections | 1,635,152 | Frozen |
| Total | 450,046,176 | 500 checkpoint tensors |

The original file mixes BF16 and FP32. All policy calculations in this first experiment use FP32 to separate the compression intervention from mixed-precision arithmetic. This makes the run heavier than inference with a fully optimised backend. The reference is the unmodified released checkpoint evaluated in the same arithmetic.

## How recovery training works

1. Run the original policy on calibration demonstrations. Forward hooks capture the inputs to selected linear layers. Each raw prefix has 128 image tokens, 48 language positions including padding, and one state. The comparison and larger runs discard padded language rows.
2. For a matrix W of shape m by n, estimate its leading singular directions with randomised SVD. Split the singular values across the two factors. Jointly rotate their latent axes three times towards binary signs. Rotation preserves the floating-point product before signs are taken.
3. Store two sign matrices A and B and three scale vectors. With a column input x, the layer evaluates `row * (A @ (latent * (B @ (col * x))))`. Each element of A and B is +1 or −1. Sharing a low-rank representation across many original entries makes sub-one-bit storage possible.
4. Use the original layer output as the target. Train floating-point copies of both sign factors and the scales, one layer at a time. Forward passes use hard signs and backward passes use a clipped straight-through gradient. Adam minimises mean squared output error divided by mean target energy. Batches sample 128 token rows with replacement. Clip gradient norm at 1. The original model parameters stay frozen.
5. Export bit-packed signs and FP16 scales. Reload before evaluating. Distinct episodes are used for recovery and diagnostics. Use identical noise for each model on each observation.

The two streams occupy `ceil(mr/8) + ceil(nr/8)` bytes. The scales add `2(m+n+r)` bytes. For 960 × 2,560 and rank 505 the tensor payload is 230,250 bytes versus 4,915,200 BF16 bytes. Header bytes appear in the actual file measurements. One example of a misleading comparison is dividing the update size by the full model size. The update requires every untouched weight.

This is a new implementation inspired by [LittleBit](https://arxiv.org/abs/2506.13771) and [LittleBit-2](https://arxiv.org/abs/2603.00042). It uses norm-based scales, a global projection coefficient and local layer distillation. It omits Samsung’s full training recipe, auxiliary residual factors, SmoothSign schedule and custom inference kernels. The unpacked reference layer stores float signs at runtime. No native binary speed or VRAM benefit is established.

## What prior work changes

| Source | Design consequence |
|---|---|
| [BitVLA](https://github.com/ustcwhy/BitVLA) | Separate model code, experiments and checkpoints. Its W1.58-A8 method uses ternary weights. Its modified SigLIP, LLaVA, OpenVLA-OFT fine-tuning and LIBERO evaluation are specific to that architecture. We keep LeRobot intact. |
| [BitVLA training](https://github.com/ustcwhy/BitVLA/blob/main/openvla-oft/vla-scripts/finetune_bitnet.py) | Their action regression objective and multi-GPU setup differ from this flow policy. A full rebuild would spend the available compute relearning behaviour. |
| [Samsung training](https://github.com/SamsungLabs/LittleBit/blob/main/main.py) | Adapt the factorisation to activations from real demonstrations. A causal language-model loss would miss the action output. |
| [SmolWAM](https://arxiv.org/abs/2610.13740) | Its Cosmos-derived world-action architecture predicts future latents too. A useful later comparison if we can match data, hardware and execution horizon. It is a separate research question. |
| [HBVLA](https://arxiv.org/abs/2602.13710), [ActQuant](https://arxiv.org/abs/2605.24011), [QVLA](https://arxiv.org/abs/2602.03782) | Low-bit policies and action-guided precision allocation have precedents. Avoid claiming that either is new. Test whether a specific binary rank budget preserves closed-loop behaviour. |
| [SmolVLA timing study](https://arxiv.org/abs/2611.36267) | Treat disk size, peak memory, latency per policy call and time to finish a task as separate measurements. |

## Review gates before a workshop claim

- **Offline**. Compare local fitting loss with action drift on the same unseen-by-recovery examples. Require an exact replay check on one observation with fixed noise. Diagnose gripper sign changes, motion components and task-level outliers. Never optimise using the final closed-loop test seeds.
- **Controls**. The current INT8 and INT4 numbers simulate symmetric weight rounding with groups of 64 and floating-point scales. They are quality references only. Add packed baselines, a matched-byte low-rank floating control, multiple seeds, and identical layer selection and training budgets before attributing a difference to the method.
- **Closed loop**. Reproduce the original model in LIBERO-Object first. Verify image orientation, state ordering, normalisation, gripper convention, resets and execution horizon. Freeze identical initial states, task text, noise schedules and timeout for every condition. Start with smoke tests, then target at least 20 paired trials per task across all ten tasks. Report per-task success, paired differences with uncertainty and failure counts. Increase trials if intervals are too wide for the claim.
- **Deployment**. Measure single-observation latency after warm-up with synchronisation and p50/p95, actual stored bytes, peak allocated memory and hardware details. Report energy only with suitable measurement. Test a packed runtime separately before claiming acceleration.
- **Decision**. When action drift grows after recovery, first inspect task-specific failures and shorten the set of compressed layers. If calibration improves and actions do not, try distilling the expert’s predicted flow on common noisy actions. Keep any new experiment separate. A credible negative result still requires controlled evidence.

The [EMC² call](https://www.emc2-ai.org/aaai-27) welcomes work in progress. Treat paper scope as conditional on the evidence. A simulated trajectory is a stronger test than matching the teacher on a few recorded frames.
