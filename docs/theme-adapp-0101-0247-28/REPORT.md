# theme-adapp-0101-0247-28 — checkpoint peak-RSS direction on the SUBOFF AD path

Config: L=16.0, steps=48, dtype=float64, threads=1, fresh-child VmHWM (peak RSS in MiB), python 3.11.6, torch 2.7.1.

## Peak RSS per arm and allocator mode (MiB, median [min, max])

| arm | default | pinned |
|---|---|---|
| baseline | 844 | 662 |
| plain | 7477 [7453, 8344] | 4512 [4492, 4515] |
| checkpoint | 11470 [10989, 11696] | 4568 [4567, 4568] |
| fused_plain | 6799 [6783, 6847] | 3737 [3731, 3740] |
| fused_ckpt | 6533 [5204, 6549] | 1460 [1458, 1461] |

## Wall time per arm (s, median)

| arm | default | pinned |
|---|---|---|
| baseline | 0.0 | 0.0 |
| plain | 22.6 | 18.8 |
| checkpoint | 20.3 | 25.1 |
| fused_plain | 17.1 | 18.7 |
| fused_ckpt | 26.9 | 27.8 |

## Derived checks

```json
{
  "checks": {
    "default": {
      "gradient_consistent": true,
      "gradient_relative_error_vs_plain": {
        "checkpoint": 0.0,
        "fused_ckpt": 3.803293974238077e-16,
        "fused_plain": 3.803293974238077e-16
      },
      "loss_consistent": true,
      "loss_relative_error_vs_plain": {
        "checkpoint": 0.0,
        "fused_ckpt": 0.0,
        "fused_plain": 0.0
      },
      "max_gradient_relative_error": 3.803293974238077e-16,
      "peak_increment_field_equivalents_per_step": {
        "checkpoint": 13.760901677492463,
        "fused_ckpt": 7.36651895020134,
        "fused_plain": 7.712074303405573,
        "plain": 8.589671988506444
      },
      "peak_ratio": {
        "checkpoint_over_plain": {
          "max": 1.53403812035433,
          "median": 1.4744167617066952,
          "min": 1.4018262274881694,
          "values": [
            1.4018262274881694,
            1.4744167617066952,
            1.53403812035433
          ]
        },
        "fused_ckpt_over_plain": {
          "max": 0.8786981752314504,
          "median": 0.7829444734708247,
          "min": 0.6959921594359475,
          "values": [
            0.7829444734708247,
            0.8786981752314504,
            0.6959921594359475
          ]
        },
        "fused_plain_over_plain": {
          "max": 0.9156658732762566,
          "median": 0.9100697705621897,
          "min": 0.8149240538804525,
          "values": [
            0.8149240538804525,
            0.9100697705621897,
            0.9156658732762566
          ]
        }
      },
      "wall_ratio": {
        "checkpoint_over_plain": 0.8986882470475602,
        "fused_ckpt_over_plain": 1.1878166808697193,
        "fused_plain_over_plain": 0.7533163818383588
      }
    },
    "pinned": {
      "gradient_consistent": true,
      "gradient_relative_error_vs_plain": {
        "checkpoint": 0.0,
        "fused_ckpt": 3.803293974238077e-16,
        "fused_plain": 3.803293974238077e-16
      },
      "loss_consistent": true,
      "loss_relative_error_vs_plain": {
        "checkpoint": 0.0,
        "fused_ckpt": 0.0,
        "fused_plain": 0.0
      },
      "max_gradient_relative_error": 3.803293974238077e-16,
      "peak_increment_field_equivalents_per_step": {
        "checkpoint": 5.0579129484611185,
        "fused_ckpt": 1.0334689087193185,
        "fused_plain": 3.9823954349541673,
        "plain": 4.986037758756753
      },
      "peak_ratio": {
        "checkpoint_over_plain": {
          "max": 1.0167012798168809,
          "median": 1.0123385393219517,
          "min": 1.0117433694783147,
          "values": [
            1.0117433694783147,
            1.0123385393219517,
            1.0167012798168809
          ]
        },
        "fused_ckpt_over_plain": {
          "max": 0.32518619787590053,
          "median": 0.3235723932541469,
          "min": 0.3229963070512133,
          "values": [
            0.3229963070512133,
            0.3235723932541469,
            0.32518619787590053
          ]
        },
        "fused_plain_over_plain": {
          "max": 0.8307260412644409,
          "median": 0.8289399868407383,
          "min": 0.8277846806654923,
          "values": [
            0.8277846806654923,
            0.8289399868407383,
            0.8307260412644409
          ]
        }
      },
      "wall_ratio": {
        "checkpoint_over_plain": 1.340277324284846,
        "fused_ckpt_over_plain": 1.4838088490705537,
        "fused_plain_over_plain": 0.9958792293168495
      }
    }
  },
  "verdicts": {
    "default_allocator_retention_fraction_plain": 0.3965565881008156,
    "default_checkpoint_inflates_peak_rss": true,
    "fused_ckpt_peak_fraction_of_pinned_plain": 0.3235723932541469,
    "fused_ckpt_reduces_pinned_peak": true,
    "pinned_checkpoint_ratio_below_default": true,
    "pinned_checkpoint_ratio_near_one": true
  }
}
```

## Reading

1. Under the inherited allocator (`default`) the library checkpoint arm has a *higher* peak RSS than the plain arm (ratio 1.474), reproducing the direction of the earlier ledger.
2. Pinning the allocator's dynamic mmap threshold (`pinned`) lowers the peak of *both* arms and collapses the mid-ratio: the checkpoint-over-plain ratio becomes 1.012. The `default` inflation is therefore allocator retention of freed multi-megabyte activations (checkpoint recomputation doubles the allocation churn), not a live-memory increase of the checkpoint arm.
3. Even with the allocator pinned, the library checkpoint path saves essentially no peak RSS: the pinned peak increment over the baseline, divided by steps x one float64 field (16868352 B), is 4.99 field-equivalents per step for plain, 5.06 for checkpoint and 1.03 for fused_ckpt. The checkpointed rollout still keeps one step-input tensor and one probe field per step in the graph, and the backward recomputation transient adds the rest of the peak.
4. Fusing the momentum-exchange force scalar into the step (`fused_ckpt`) removes the per-step probe retention: its pinned peak is 0.324 x the pinned plain peak, with loss/gradient relative errors vs plain of 0.00e+00 / 3.80e-16.
5. Wall-time ratios are taken from per-arm medians; the `default` mode wall times show cold-start spread (first repeat of an arm is slower), so the `pinned` medians are the more stable wall-time reading.

