"""Fetch missing primary volumes before checking the locked split."""

import json

from p2_freeze import BGS, ROOT, SPLITS


def prepare(root, samples):
    def missing(keys):
        return any(not (root / samples[k]["path"]).is_file() for k in keys)

    if missing(("Ruhr4", "Ruhr8")):
        from download_data import RAW, ruhr

        RAW.mkdir(parents=True, exist_ok=True)
        ruhr()
    manifest = root / "data/manifest.json"
    records = json.loads(manifest.read_text())
    has_bgs = any(r["doi"] == samples["AH"]["doi"] for r in records)
    if missing(BGS):
        from bgs import load

        load()
    if not has_bgs:
        # Running P1 alone can leave only the Ruhr and historical DRP records.
        from bgs_check import OUT, verify_data

        records.append(verify_data(OUT / "bgs.json"))
        manifest.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    prepare(ROOT, json.loads(SPLITS.read_text())["samples"])
