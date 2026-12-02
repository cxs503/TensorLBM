# SUBOFF published checkpoint runtime receipt

Actual CPU model load at main 65a7b903325c, not an inference or a numerical validation. The unchanged 15,901,363-byte published checkpoint has the original SHA-256, loads with `torch.load(..., weights_only=True)`, and both supported encoder and decoder accept the state dictionaries strictly, with no missing or unexpected keys and finite tensors. See [machine receipt](checkpoint-load.json) and [executed verifier](checkpoint-verify.py.txt).

The documented original `suboff8` snapshot channels (p/ux/uy/uz .npy) are absent in the Git tree and the documented local source paths are unavailable; no mock or substitute was used. The public default checkpoint path and URL remain unchanged and external durable download/full original-data inference remain outstanding. Therefore `models/` is retained. See [root verification ledger](../../../../../docs/architecture/migrations/retained-roots-real-replay-2026-12-01.json).
