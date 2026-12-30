# X162 claim — audit of the X149 self-verification gate

- Task key: `theme-suboff-1230-0812-62`
- Scenario: `suboff`
- Serves: `pending-card` — protect the SUBOFF main-anchor C_T error budget by preventing corrupted checkpoint-audit summaries from entering the confirmation evidence chain.
- Task: independently challenge X149 `verify_committed` and its raw JSON loading with 24 predeclared mutations, then deliver a strict all-artifact evidence gate.
- Why this is worth doing: X149 checks selected summary values and Markdown tokens but does not bind the complete JSON payload, exact Markdown, or reviewed source artifacts. A false pass at this boundary can launder an unsupported audit conclusion into later resistance-error decisions.
- Deduplication: reviewed the common and theme rules, the shared protocol, all finding titles/conclusions, the ledger tail, the latest 60 claims, the latest 30 repository commits, and the open-PR list. Searched for X149/X162, self-verification, duplicate keys, NaN, and source-artifact binding. X149 audits X148; no independent audit of X149's own `--verify` path was found.
- Acceptance: X149 falsely accepts 24/24 predeclared mutations; X162 rejects 24/24 and accepts 6/6 legal reorderings; X149 `--verify` remains successful after X148 Markdown or X144 baseline JSON alteration; pytest >=35 passes; `--check-evidence` returns 0; every added file passes the strict site scan.
- Budget: 0 solver steps, 0 remote jobs, 0 accelerator jobs, 0 node-hours; static mutation replay and pytest only.
