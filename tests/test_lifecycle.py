import json

from shiftguard.lifecycle import AuditLog, verify


def test_audit_chain_detects_an_edit(tmp_path):
    f = tmp_path / "audit.jsonl"
    log = AuditLog(f)
    for t in range(5):
        log.write("monitor", t, ks_drift=False)
    log.write("rollback", 4, from_version="v2", to_version="v1")
    assert verify(f) == {"ok": True, "records": 6, "head_sha256": log.prev}
    lines = f.read_text().splitlines()
    rec = json.loads(lines[2])
    rec["ks_drift"] = True  # tamper with one record
    lines[2] = json.dumps(rec, sort_keys=True)
    f.write_text("\n".join(lines) + "\n")
    out = verify(f)
    assert out["ok"] is False and out["first_bad_record"] == 3
