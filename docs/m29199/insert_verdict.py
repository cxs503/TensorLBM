#!/usr/bin/env python3
"""m29199: 落表 tensor_maturity_verdicts（m23004 交差审计 verdict）"""
import json, subprocess

ev = json.load(open("/root/tp-agent/work/m29199/docs/m29199/verdict_evidence.json"))
ev_str = json.dumps(ev, ensure_ascii=False)

sql = f"""
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorLBM', 'm23004 XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION', 29199, 2,
        '{ev_str.replace("'", "''")}'::jsonb, 'board-audit')
ON CONFLICT (repo, scope, verdict_by)
DO UPDATE SET level = EXCLUDED.level, evidence = EXCLUDED.evidence, gate_state = 'pending'
RETURNING id, repo, scope, mission_id, level, verdict_by, gate_state;
"""
open("/tmp/m29199_verdict.sql", "w").write(sql)
r = subprocess.run(
    ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform", "-f", "/tmp/m29199_verdict.sql"],
    capture_output=True, text=True)
print("STDOUT:", r.stdout)
print("STDERR:", r.stderr[:500])
