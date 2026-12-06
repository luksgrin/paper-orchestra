> SYNTHETIC TEST DATA. Every number below is fabricated to test the pipeline. No experiment was run.

## 1. Experimental Setup

- **Datasets:** CIFAR-100 (50,000 train / 10,000 test, 100 classes) and Tiny-ImageNet (100,000 train / 10,000 validation, 200 classes). Images are resized to 224x224.
- **Student models:** ViT-Tiny/16 (5.7M parameters) and ViT-Small/16 (22.1M parameters), trained from scratch.
- **Teacher model:** ViT-Base/16 (86.6M parameters) fine-tuned on each target dataset. Teacher top-1: 91.8% on CIFAR-100, 84.6% on Tiny-ImageNet.
- **Training:** 300 epochs, AdamW, base learning rate 1e-3, cosine decay, 20 warmup epochs, weight decay 0.05, batch size 512, RandAugment, Mixup 0.8, CutMix 1.0, label smoothing 0.1.
- **WarmStart-KD defaults:** warm-start length K = 30 epochs (10% of training), cosine feature loss on patch tokens, progressive unlocking of 12 block pairs, linear projectors.
- **Hardware:** 4x A100 40GB. All results are the mean of 3 seeds; standard deviation is at most 0.2 points unless noted.
- **Metrics:** top-1 accuracy (%), and teacher compute measured as teacher forward passes relative to full-length distillation (100%).

**Baselines:**
- *Scratch:* supervised training, no teacher.
- *Logit KD:* soft-label distillation for all 300 epochs, temperature 4.
- *Token KD:* distillation-token approach with hard teacher labels for all 300 epochs.
- *Feature KD (full):* feature matching on all block pairs for all 300 epochs.

## 2. Main Results

**Table 1: Top-1 accuracy (%) and teacher compute.**

| Method | Teacher compute | ViT-Tiny CIFAR-100 | ViT-Tiny Tiny-ImageNet | ViT-Small CIFAR-100 | ViT-Small Tiny-ImageNet |
|---|---|---|---|---|---|
| Scratch | 0% | 72.4 | 58.1 | 76.9 | 63.5 |
| Logit KD | 100% | 77.8 | 63.9 | 81.2 | 68.4 |
| Token KD | 100% | 78.3 | 64.6 | 81.9 | 69.0 |
| Feature KD (full) | 100% | 78.9 | 65.2 | 82.3 | 69.7 |
| **WarmStart-KD (ours)** | **10%** | **79.4** | **65.8** | **82.6** | **70.1** |

- WarmStart-KD is the best method in all four settings while using 10% of the teacher compute.
- Gain over Scratch: +7.0 / +7.7 points for ViT-Tiny, +5.7 / +6.6 points for ViT-Small.
- Gain over the strongest full-length baseline (Feature KD): +0.5 / +0.6 for ViT-Tiny, +0.3 / +0.4 for ViT-Small.
- Wall-clock training time for ViT-Tiny on CIFAR-100: Scratch 6.1 h, Logit KD 14.8 h, Feature KD (full) 15.6 h, WarmStart-KD 7.2 h.

## 3. Training Dynamics

**Table 2: ViT-Tiny on CIFAR-100, test top-1 (%) at selected epochs.**

| Epoch | Scratch | Logit KD | WarmStart-KD |
|---|---|---|---|
| 10 | 14.2 | 16.8 | 24.5 |
| 30 | 38.6 | 43.1 | 55.7 |
| 60 | 54.3 | 60.2 | 67.9 |
| 100 | 62.8 | 68.4 | 72.6 |
| 150 | 67.5 | 72.9 | 75.4 |
| 200 | 70.1 | 75.6 | 77.5 |
| 250 | 71.8 | 77.2 | 78.9 |
| 300 | 72.4 | 77.8 | 79.4 |

- The largest gap appears at the end of the warm-start phase (epoch 30): +17.1 points over Scratch and +12.6 over Logit KD.
- The gap narrows over training but never closes; WarmStart-KD leads at every checkpoint.
- No accuracy drop is observed at the phase boundary when the teacher is removed.

## 4. Ablations (ViT-Tiny, CIFAR-100)

**Table 3a: Warm-start length K.**

| K (epochs) | Teacher compute | Top-1 (%) |
|---|---|---|
| 0 (Scratch) | 0% | 72.4 |
| 10 | 3.3% | 76.8 |
| 20 | 6.7% | 78.7 |
| 30 | 10% | 79.4 |
| 60 | 20% | 79.5 |
| 150 | 50% | 79.3 |
| 300 | 100% | 78.9 |

- Accuracy saturates at K = 30. Extending the feature phase beyond 20% of training gives no gain, and supervising for the whole run is slightly worse.

**Table 3b: Component ablations at K = 30.**

| Variant | Top-1 (%) |
|---|---|
| Full WarmStart-KD | 79.4 |
| All layers supervised from epoch 1 (no progressive unlocking) | 78.1 |
| Class token only (no patch tokens) | 76.9 |
| MSE loss instead of cosine | 78.8 |
| Shallow half of the blocks only (pairs 1-6) | 78.6 |
| Deep half of the blocks only (pairs 7-12) | 75.3 |
| Classification loss disabled during phase 1 | 78.9 |

- Patch-token supervision matters most: restricting to the class token costs 2.5 points.
- Supervising only shallow blocks recovers most of the benefit (-0.8), while supervising only deep blocks loses most of it (-4.1).
- Progressive unlocking is worth 1.3 points.

**Table 3c: Teacher size at K = 30.**

| Teacher | Teacher top-1 (%) | Student top-1 (%) |
|---|---|---|
| ViT-Small/16 | 88.7 | 78.6 |
| ViT-Base/16 | 91.8 | 79.4 |
| ViT-Large/16 | 93.1 | 79.5 |

- A larger teacher helps only marginally beyond ViT-Base.

## 5. Observations and Limitations

- Linear CKA between student and teacher features at epoch 30 is 0.81 for WarmStart-KD versus 0.34 for Scratch (averaged over blocks). By epoch 300, with no teacher since epoch 30, it decays to 0.62, still well above Scratch at 0.41.
- The result supports the hypothesis that early feature alignment accounts for most of the benefit of distillation for small ViTs.
- Limitations: experiments cover only two mid-sized datasets and 224x224 inputs; ImageNet-1k scale was not tested. Student and teacher share the same patch size and depth, so block pairing is trivial; heterogeneous pairs (for example a CNN teacher) were not explored. The method still requires a fine-tuned teacher on the target dataset.
