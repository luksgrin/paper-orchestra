> SYNTHETIC TEST DATA. This idea and all associated results are fabricated to test the pipeline.

## Problem Statement

Small vision transformers (ViT-Tiny, ViT-Small) trained from scratch on mid-sized datasets lag well behind convolutional networks of similar size. Knowledge distillation from a larger teacher closes part of the gap, but it has two practical costs:

1. **Wasted early epochs.** At the start of training the student's features are close to random, so matching the teacher's final logits gives a noisy, high-variance signal. Much of the first third of training is spent recovering from this.
2. **Teacher cost for the whole run.** Standard distillation runs a forward pass of the teacher on every batch for every epoch, which dominates wall-clock time when the teacher is much larger than the student.

## Core Hypothesis

The teacher is most useful early, and what the student needs early is not the teacher's final predictions but its intermediate representations. We hypothesize that a short, feature-level distillation phase at the start of training, followed by ordinary supervised training with no teacher, matches or beats full-length logit distillation at a fraction of the teacher compute.

## Proposed Methodology (High-Level Technical Approach)

We propose **WarmStart-KD**, a two-phase training schedule.

**Phase 1: Layer-wise feature warm start (first K epochs)**
- The student's blocks are paired with teacher blocks at matching relative depth.
- Each student block output is passed through a lightweight linear projector and trained to match the paired teacher block output under a cosine-similarity loss on patch tokens.
- Supervision is applied progressively: block pairs are unlocked from shallow to deep on a linear schedule across the K epochs, so shallow layers stabilize before deeper ones are constrained.
- The classification loss is active from the first epoch, with a small weight that ramps up as feature losses are unlocked.

**Phase 2: Teacher-free training (remaining epochs)**
- The teacher and all projectors are dropped.
- The student trains with standard cross-entropy and the usual augmentation recipe.
- The learning rate schedule is continuous across the phase boundary; there is no restart.

**Design choices to validate**
- Warm-start length K as a fraction of total epochs.
- Progressive unlocking versus supervising all layers from the first epoch.
- Feature matching on patch tokens versus the class token only.
- Sensitivity to teacher size.

## Expected Contribution

- A distillation schedule that uses the teacher for only a small fraction of training.
- Evidence that early feature alignment, not sustained logit matching, accounts for most of the benefit of distillation for small ViTs.
- An analysis of which layers benefit most from early supervision.
