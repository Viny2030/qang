from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qang import qprereg_v021, qv021_fronts
from qang.qaudit import effect_decision
from qang.qfalsify import file_sha256, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v021.prereg"
MANIFEST = ROOT / "examples" / "data" / "v021.manifest"

def _read_rows(path, columns):
    rows=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"): continue
        parts=line.split()
        if len(parts)!=columns: raise ValueError(f"{path.name}: expected {columns} cols")
        rows.append(parts)
    return rows

def verify_preregistration():
    rows=_read_rows(PREREG,5)
    if [r[0] for r in rows] != list(qprereg_v021.topics()):
        raise ValueError("v021.prereg topics mismatch")
    code_path=ROOT/rows[0][3]
    code_digest=file_sha256(str(code_path))
    for topic,digest,stored_cd,stored_path,ts in rows:
        payload=qprereg_v021.prediction(topic)
        if stored_path!=rows[0][3] or stored_cd!=code_digest or not ts:
            raise ValueError(topic)
        if not verify_registration_with_code(payload,str(code_path),digest,code_digest):
            raise ValueError(topic)
    return [r[0] for r in rows]

def verify_manifest():
    rows=_read_rows(MANIFEST,2)
    required={"qang/qprereg_v021.py","qang/qv021_fronts.py","tests/test_qprereg_v021.py","tests/test_qv021_fronts.py","tools/verify_v021.py"}
    reported={p for p,_ in rows}
    if required-reported: raise ValueError(required-reported)
    for path,d in rows:
        if file_sha256(str(ROOT/path))!=d: raise ValueError(path)
    return sorted(reported)

def verify_fronts():
    assert set(qv021_fronts.FRONT_FUNCS)==set(qprereg_v021.topics())
    out={}
    for topic in qprereg_v021.topics():
        p=qprereg_v021.prediction(topic)
        v=qv021_fronts.FRONT_FUNCS[topic]()
        if p["direction"]=="gain": assert v>p["threshold"], (topic,v)
        else: assert v<=p["threshold"], (topic,v)
        out[topic]=f"value={v:.6g}"
    return out

def main():
    checks=verify_preregistration(); manifest=verify_manifest(); fronts=verify_fronts()
    print("v021 prereg: "+", ".join(checks))
    print(f"v021 manifest: {len(manifest)} files verified")
    for k,v in fronts.items(): print(f"{k}: {v}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
