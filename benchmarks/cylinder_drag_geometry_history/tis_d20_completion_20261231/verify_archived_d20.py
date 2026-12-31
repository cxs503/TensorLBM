"""Recompute D20 force metrics from lossless archived values, without checkpoint."""
import base64
import gzip
import json
import math
from pathlib import Path
import sys
from tensorlbm.cylinder_bfl_control_volume import (
    CYLINDER_RE100_CD_REFERENCE, CYLINDER_RE100_ST_REFERENCE,
    estimate_strouhal_from_lift,
)
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'tis_wake_evidence_20261231'))
from archive_force_history import verify, FIELDS

def main():
    archive=root/'D20-raw'
    verify(archive)
    m=json.loads((archive/'manifest.json').read_text())
    a=json.loads((root/'D20-audit.json').read_text())
    assert m['step']==a['actual_steps']==20000 and m['sample_count']==a['history_samples']==16000
    assert m['source_checkpoint_sha256']==a['checkpoint_sha256'] and m['configuration']==a['configuration']
    c=m['configuration']
    den=c['radius']*c['lattice_speed']**2*c['shape_zyx'][0]
    histories={f:[] for f in FIELDS}
    for chunk in m['chunks']:
        rows=json.loads(gzip.decompress(base64.decodebytes((archive/chunk['path']).read_bytes())))
        for f in FIELDS:
            histories[f].extend(v/den for v in rows[f])
    drag,link,lift=[histories[f] for f in FIELDS]
    cd=math.fsum(drag)/len(drag)
    cd_link=math.fsum(link)/len(link)
    st,cycles=estimate_strouhal_from_lift(lift,lattice_speed=c['lattice_speed'],diameter=2*c['radius'])
    for key,value in [('cd',cd),('cd_link',cd_link),('strouhal',st),('cycles',cycles)]:
        assert math.isclose(a[key],value,rel_tol=1e-12,abs_tol=1e-12),key
    assert a['gates']['drag_5pct']==(abs(cd/CYLINDER_RE100_CD_REFERENCE-1)<=.05)
    assert a['gates']['st_5pct']==(abs(st/CYLINDER_RE100_ST_REFERENCE-1)<=.05)
    assert a['admitted']==all(a['gates'].values())==False
    print(f'Archive verified: Cd={cd:.12g}, St={st:.12g}, physical admission=false')

if __name__=='__main__':
    main()
