"""Use the public project tree and single-file links exposed by Digital Porous Media."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/raw"
OUT = ROOT / "_reports/p1_5"
MAP = {
    "265": {
        2: "clay minerals",
        3: "quartz-feldspar",
        4: "calcite cementation",
        5: "other minerals",
        6: "brine",
        7: "oil",
    },
    "305": {
        0: "pore",
        1: "clay (illite-dominated)",
        2: "quartz",
        3: "feldspar",
        4: "micas",
        5: "high-density minerals including pyrite",
    },
}


def check(link):
    p = subprocess.run(
        [
            "curl",
            "--range",
            "0-63",
            "-fsSL",
            "--max-filesize",
            "1048576",
            "--max-time",
            "20",
            "-o",
            "/dev/null",
            "-w",
            "%{http_code} %{size_download}",
            link,
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    return {
        "url": link,
        "http_and_bytes": p.stdout,
        "exit": p.returncode,
        "stderr": p.stderr.strip(),
    }


def enrich(record, number, refresh=False):
    name = "DRP-" + number
    tree = CACHE / (name + "-tree.json")
    url = f"https://digitalporousmedia.org/api/projects/drp.project.published.{name}/tree/"
    if refresh or not tree.exists():
        content = subprocess.check_output(["curl", "-fsSL", "--max-time", "60", url])
        assert json.loads(content)["tree"][0]["metadata"]["project_id"].endswith(name)
        tree.write_bytes(content)
    root = json.loads(tree.read_text())["tree"][0]
    files = []
    for sample in root["children"]:
        for ds in sample["children"]:
            meta = ds["metadata"]
            assert meta["voxel_units"] == "micrometer" and meta["is_segmented"] == "yes"
            xyz = [float(meta["voxel_" + k]) for k in "xyz"]
            assert len(set(xyz)) == 1
            for obj in ds["fileObjs"]:
                if not obj["name"].endswith((".am", ".raw")):
                    continue
                val = obj["value"]
                shape = [val.get(k) for k in ("numberOfImages", "height", "width")]
                files.append(
                    {
                        "filename": obj["name"],
                        "voxel_um": xyz[0],
                        "shape_zyx": shape if all(shape) else None,
                        "url": f"https://web.corral.tacc.utexas.edu/digitalporousmedia/{name}/"
                        + quote(obj["path"]),
                        "sha256": None,
                    }
                )
    assert files
    record.update(
        tree=url,
        reported_volumes=files,
        voxel_um=files[0]["voxel_um"],
        shape_zyx=files[0]["shape_zyx"],
        label_map=MAP.get(number),
        mapping_basis="Portal metadata only; not verified against volume bytes",
    )
    return files


def main():
    path = ROOT / "data/manifest.json"
    manifest = json.loads(path.read_text())
    links = []
    for r in manifest:
        if "DRP-" not in r.get("metadata", ""):
            continue
        number = r["metadata"].rstrip("/").split("-")[-1]
        files = enrich(r, number, True)
        links.extend(f["url"] for f in files)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(check, links))
    (OUT / "direct-links.json").write_text(json.dumps(results, indent=2) + "\n")
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(len(results), "file probes, exit codes:", [r["exit"] for r in results])


if __name__ == "__main__":
    main()
