r"""Climate normals at each bridge: the 1 km mesh normals of the National Land Numerical Information.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.datasets.climate build --out ../data/derived/inspection_vlm/v1/climate

国土数値情報「平年値（気候）メッシュ」(G02, 2022 edition: JMA's mesh normals for 1991-2020), one
zip per first-order mesh (``G02-22_<mesh>-jgd_GML.zip``), downloaded once into ``--cache``.
Terms: non-commercial use with the source stated (出典：国土数値情報（平年値（気候）メッシュ）
（国土交通省）), no redistribution of the data; so the zips and the joined table stay under
data/derived (gitignored). Each bridge of the karte (北緯, 東経) gets its third-order (1 km) mesh
code (JIS X 0410) and these normals:

- ``temp_mean``: annual mean temperature (G02_053, deg C);
- ``temp_jan_min``: January mean daily minimum (G02_016, deg C), a proxy for freezing;
- ``precip``: annual precipitation (G02_014, mm);
- ``snow_depth_max``: annual maximum snow depth (G02_058, cm), where de-icing salt is used.

Written: ``bridges.jsonl.gz`` keyed by the salted bridge id the element panel uses (``bridge``),
and ``stats.json`` (bridges, meshes, missing). Used as bridge covariates by ``panel_forecast
--climate`` (S7: does climate account for the site spread of recorded change?).
"""

import argparse
import io
import json
import math
import urllib.request
import xml.etree.ElementTree as ET  # noqa: N817
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from alg.core.inspection_record.splits import salted_digest
from cgm_ml.datasets.inspection_pairs import ID_LENGTH, ROOT, read_jsonl_gz, write_jsonl_gz

URL = "https://nlftp.mlit.go.jp/ksj/gml/data/G02/G02-22/G02-22_{mesh}-jgd_GML.zip"
MISSING = 999999
FIELDS = {  # output name -> (attribute, scale)
    "temp_mean": ("G02_053", 0.1),
    "temp_jan_min": ("G02_016", 0.1),
    "precip": ("G02_014", 0.1),
    "snow_depth_max": ("G02_058", 1.0),
}
USER_AGENT = "academic-research-climate-normals/0.1"


def mesh3(lat: float, lon: float) -> str:
    """The third-order (about 1 km) mesh code of a point (JIS X 0410)."""
    p, lat_rest = divmod(lat * 1.5, 1.0)
    u, lon_rest = divmod(lon - 100.0, 1.0)
    q, lat_rest = divmod(lat_rest * 8, 1.0)
    v, lon_rest = divmod(lon_rest * 8, 1.0)
    r = math.floor(lat_rest * 10)
    w = math.floor(lon_rest * 10)
    return f"{int(p):02d}{int(u):02d}{int(q)}{int(v)}{r}{w}"


def parse_gml(data: bytes, wanted: set[str] | None = None) -> dict[str, dict[str, int]]:
    """mesh code -> {attribute: integer value} from one GML file (attributes G02_001..084)."""
    out: dict[str, dict[str, int]] = {}
    current: dict[str, str] = {}
    for _, elem in ET.iterparse(io.BytesIO(data), events=("end",)):
        name = elem.tag.rsplit("}", 1)[-1]
        if name.startswith("G02_"):
            current[name] = (elem.text or "").strip()
        elif current and "G02_001" in current:
            mesh = current.pop("G02_001")
            if wanted is None or mesh in wanted:
                out[mesh] = {k: int(v) for k, v in current.items() if v.lstrip("-").isdigit()}
            current = {}
            elem.clear()
    return out


def _int(value: object) -> int | None:
    text = str(value).strip() if value is not None else ""
    return int(float(text)) if text.lstrip("-").replace(".", "", 1).isdigit() else None


def parse_geojson(data: bytes, wanted: set[str] | None = None) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for feature in json.loads(data.decode("utf-8")).get("features", []):
        props = feature.get("properties") or {}
        mesh = str(props.get("G02_001", "")).strip()
        if mesh and (wanted is None or mesh in wanted):
            out[mesh] = {k: v for k, v in ((k, _int(x)) for k, x in props.items()
                                           if k.startswith("G02_") and k != "G02_001")
                         if v is not None}  # fmt: skip
    return out


def parse_dbf(data: bytes, wanted: set[str] | None = None) -> dict[str, dict[str, int]]:
    """A Shapefile's attribute table (dBASE III): numbers and the mesh code only."""
    n_records = int.from_bytes(data[4:8], "little")
    header_len = int.from_bytes(data[8:10], "little")
    record_len = int.from_bytes(data[10:12], "little")
    fields, pos = [], 32
    while data[pos] != 0x0D:  # noqa: PLR2004
        name = data[pos : pos + 11].split(b"\0", 1)[0].decode("ascii", errors="replace")
        fields.append((name, data[pos + 16]))
        pos += 32
    out: dict[str, dict[str, int]] = {}
    for i in range(n_records):
        start = header_len + i * record_len + 1  # the deletion flag first
        values, offset = {}, start
        for name, length in fields:
            values[name] = data[offset : offset + length].decode("ascii", errors="replace").strip()
            offset += length
        mesh = values.get("G02_001", "")
        if mesh and (wanted is None or mesh in wanted):
            out[mesh] = {k: v for k, v in ((k, _int(x)) for k, x in values.items()
                                           if k.startswith("G02_") and k != "G02_001")
                         if v is not None}  # fmt: skip
    return out


def read_zip(blob: bytes, wanted: set[str] | None = None) -> dict[str, dict[str, int]]:
    """GeoJSON if the zip holds it, else the Shapefile's table, else the GML."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        for suffix, parse in ((".geojson", parse_geojson), (".dbf", parse_dbf),
                              (".xml", parse_gml), (".gml", parse_gml)):  # fmt: skip
            found = [n for n in names if n.lower().endswith(suffix)]
            if found:
                out: dict[str, dict[str, int]] = {}
                for name in found:
                    out.update(parse(z.read(name), wanted))
                if out:
                    return out
    return {}


def fetch(mesh1: str, cache: Path) -> bytes:
    """One first-order mesh's zip, from the cache or the National Land Numerical Information."""
    path = cache / f"G02-22_{mesh1}-jgd_GML.zip"
    if not path.exists():
        request = urllib.request.Request(
            URL.format(mesh=mesh1), headers={"User-Agent": USER_AGENT}
        )  # noqa: S310
        with urllib.request.urlopen(request, timeout=120) as reply:  # noqa: S310 (https, fixed host)
            data = reply.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path.read_bytes()


def normals(values: Mapping[str, int]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for name, (attr, scale) in FIELDS.items():
        v = values.get(attr)
        out[name] = None if v is None or v == MISSING else round(v * scale, 2)
    return out


def bridge_points(root: Path) -> list[tuple[str, float, float]]:
    """(bridge id, latitude, longitude) of every karte bridge with coordinates."""
    out = []
    for path in sorted((root / "raw").glob("*/bridge_card.jsonl.gz")):
        for row in read_jsonl_gz(path):
            try:
                lat, lon = float(row["北緯"]), float(row["東経"])
            except (KeyError, TypeError, ValueError):
                continue
            if 20 < lat < 50 and 120 < lon < 155:  # noqa: PLR2004 - inside Japan
                out.append((str(row["橋梁管理番号"]), lat, lon))
    return out


def normals_for(
    points: Iterable[tuple[str, float, float]], cache: Path
) -> dict[str, dict[str, float | None]]:
    """id -> normals of each (id, latitude, longitude), fetching the first-order meshes needed."""
    pts = list(points)
    wanted = {mesh3(lat, lon) for _, lat, lon in pts}
    table: dict[str, dict[str, int]] = {}
    for mesh1 in sorted({m[:4] for m in wanted}):
        table.update(read_zip(fetch(mesh1, cache), wanted))
    return {pid: normals(table.get(mesh3(lat, lon), {})) for pid, lat, lon in pts}


def build(
    points: Iterable[tuple[str, float, float]], salt: str, table: Mapping[str, Mapping[str, int]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows, missing = [], 0
    for bid, lat, lon in points:
        mesh = mesh3(lat, lon)
        values = normals(table.get(mesh, {}))
        missing += all(v is None for v in values.values())
        rows.append({"bridge": salted_digest(salt, "bridge", bid)[:ID_LENGTH], "mesh": mesh,
                     **values})  # fmt: skip
    return rows, {
        "bridges": len(rows),
        "meshes": len({r["mesh"] for r in rows}),
        "missing": missing,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["build"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, default=None, help="default: <out>/zips")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    salt = (args.root / "SALT").read_text(encoding="utf-8").strip()
    points = bridge_points(args.root)
    wanted = {mesh3(lat, lon) for _, lat, lon in points}
    table: dict[str, dict[str, int]] = {}
    for mesh1 in sorted({m[:4] for m in wanted}):
        table.update(read_zip(fetch(mesh1, args.cache or args.out / "zips"), wanted))
    rows, stats = build(points, salt, table)
    write_jsonl_gz(args.out / "bridges.jsonl.gz", rows)
    stats["first_order_meshes"] = len({m[:4] for m in wanted})
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
