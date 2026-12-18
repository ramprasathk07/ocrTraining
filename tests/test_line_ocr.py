import io

import pytest
from PIL import Image

from dataEngine.records import read_crops
from dataEngine.sources.line_ocr_v4 import convert


def test_real_and_synthetic_sources(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    def row(id, source, crop, text, category="hindi"):
        data = io.BytesIO()
        Image.new("L", (40, 12), 0).save(data, format="PNG")
        image = {"bytes": data.getvalue(), "path": None}
        return dict(
            id=id,
            image=image,
            reference=text,
            data_source=source,
            category=category,
            crop_type=crop,
        )

    rows = [
        row("r1", "real", "body_line", " पहली पंक्ति "),
        row("r2", "real", "blank_speck", "."),
        row("s1", "synthetic", "synthetic_line", "line", "english"),
        row("s2", "synthetic", "synthetic_word", "शब्द"),
    ]
    for name in ("train-00000-of-00001", "validation-00000-of-00001", "test-00000-of-00001"):
        split_rows = [dict(r, id=f"{name[:2]}{r['id']}") for r in rows]
        pq.write_table(pa.Table.from_pylist(split_rows), tmp_path / f"{name}.parquet")
    for kind, expected in (
        ("real", {("line", "पहली पंक्ति")}),
        ("synthetic", {("line", "line"), ("word", "शब्द")}),
    ):
        out = tmp_path / kind
        convert(dict(name=kind, root=str(tmp_path), data_source=kind), out, 1)
        records = read_crops(out)
        assert {r.split for r in records} == {"train", "dev", "test"}
        assert {(r.level, r.text) for r in records} == expected
        assert all((out / r.image).is_file() and r.script == "printed" for r in records)
