# SUBOFF closed-loop verification history

These three tools accompany the September 2026 SUBOFF surrogate studies. Run commands from the repository root.

| Study | Published report | Driver |
| --- | --- | --- |
| Single-Re search | [Closed-loop demo](../../../docs/l2_closed_loop_20260908.md) | `python development/verification/suboff-l2-closed-loop/l2_closed_loop_demo.py` |
| Claim certification | [Certification](../../../docs/l2_loop_certify_20260908.md) | `python development/verification/suboff-l2-closed-loop/l2_closed_loop_certify.py` |
| Mission-profile search | [Multi-Re search](../../../docs/l2_closed_loop_multire_20260908.md) | `python development/verification/suboff-l2-closed-loop/l2_closed_loop_multire.py` |

The drivers use the [serving walkthrough](../../../docs/l2_serving_walkthrough_20260906.md) and the canonical TensorLBM installation. The reports and generated provenance preserve the original research scope and historical results. The [migration ledger](../../../docs/architecture/migrations/suboff-l2-closed-loop-tools-2026-12-09.json) records the original script objects, verified CLI compatibility, and unavailable run files and datasets.
