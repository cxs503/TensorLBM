# T14 non-pinned retest evidence check

- Passed: `True`
- Metrics files: `0`
- Receipts: `1`
- Error findings: `0`

## Ledger contract

```text
{
  "units": {
    "allocated_domain_s": "domain-seconds",
    "busy_domain_s": "domain-seconds",
    "t_serial_list_s": "domain-seconds on one domain",
    "waste_domain_s": "domain-seconds",
    "utilisation": "ratio",
    "effective_efficiency": "ratio",
    "waste_pct_of_allocated": "percent"
  },
  "formulas": {
    "allocated_domain_s": "n_domains * wall_s",
    "busy_domain_s": "sum(item_cpu_s) / cores_per_domain",
    "utilisation": "busy_domain_s / allocated_domain_s",
    "speedup_vs_single_domain": "t_serial_list_s / wall_s",
    "effective_efficiency": "speedup_vs_single_domain / n_domains",
    "waste_domain_s": "allocated_domain_s - t_serial_list_s",
    "waste_pct_of_allocated": "100 * waste_domain_s / allocated_domain_s",
    "waste_closure": "waste_domain_s = idle + interference - baseline_slack"
  },
  "counting_rule": "Only complete, non-truncated rounds with n_done == n_ok == n_items count.",
  "execution_rule": "The in-job command must not contain node-selection flags."
}
```

## Findings

No blocking findings.
