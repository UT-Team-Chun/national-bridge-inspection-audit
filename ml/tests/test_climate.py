"""Climate normals at bridges: mesh codes and the three formats the zips may hold."""

import io
import json
import struct
import zipfile
from pathlib import Path

from cgm_ml.datasets.climate import (
    build,
    mesh3,
    normals,
    normals_for,
    parse_dbf,
    parse_gml,
    read_zip,
)


def test_mesh3_of_tokyo_station() -> None:
    assert mesh3(35.681236, 139.767125) == "53394611"


def _dbf(rows: list[dict[str, str]], fields: list[tuple[str, int]]) -> bytes:
    header_len = 32 + 32 * len(fields) + 1
    record_len = 1 + sum(n for _, n in fields)
    out = bytearray(struct.pack("<B3BIHH20x", 3, 26, 11, 22, len(rows), header_len, record_len))
    for name, length in fields:
        out += struct.pack("<11sc4xB15x", name.encode(), b"C", length)
    out += b"\r"
    for row in rows:
        out += b" " + b"".join(row[name].ljust(length).encode() for name, length in fields)
    return bytes(out)


def _zip(name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, data)
    return buf.getvalue()


def test_the_three_formats_give_the_same_normals() -> None:
    values = {"G02_001": "53394611", "G02_053": "158", "G02_016": "12", "G02_014": "15985",
              "G02_058": "999999"}  # fmt: skip
    geo = {"features": [{"properties": values}]}
    fields = [(k, 8) for k in values]
    gml = ("<r xmlns:k='u'><k:f>" + "".join(f"<k:{k}>{v}</k:{k}>" for k, v in values.items())
           + "</k:f></r>").encode()  # fmt: skip
    for blob in (_zip("a.geojson", json.dumps(geo).encode()), _zip("b.dbf", _dbf([values], fields)),
                 _zip("c.xml", gml)):  # fmt: skip
        table = read_zip(blob, {"53394611"})
        assert normals(table["53394611"]) == {"temp_mean": 15.8, "temp_jan_min": 1.2,
                                              "precip": 1598.5, "snow_depth_max": None}  # fmt: skip
    assert parse_dbf(_dbf([values], fields), {"99999999"}) == {}
    assert parse_gml(gml, None)["53394611"]["G02_053"] == 158  # noqa: PLR2004


def test_build_writes_salted_bridges(tmp_path: Path) -> None:
    rows, stats = build([("B1", 35.681236, 139.767125)], "s", {"53394611": {"G02_053": 158}})
    assert stats == {"bridges": 1, "meshes": 1, "missing": 0}
    assert rows[0]["mesh"] == "53394611" and rows[0]["temp_mean"] == 15.8  # noqa: PLR2004
    assert len(rows[0]["bridge"]) == 16  # noqa: PLR2004


def test_normals_for_points_reads_the_cached_zip(tmp_path: Path) -> None:
    values = {"G02_001": "53394611", "G02_053": "158", "G02_016": "12", "G02_014": "15985",
              "G02_058": "3"}  # fmt: skip
    (tmp_path / "G02-22_5339-jgd_GML.zip").write_bytes(
        _zip("a.geojson", json.dumps({"features": [{"properties": values}]}).encode())
    )
    out = normals_for([("35.681236,139.767125", 35.681236, 139.767125)], tmp_path)
    assert out["35.681236,139.767125"]["snow_depth_max"] == 3.0  # noqa: PLR2004
