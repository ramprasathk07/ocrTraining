from PIL import Image

from dataEngine.records import CropRecord, write_jsonl
from scripts.export_samples import export


def test_export_masks_pages_and_writes_targets(tmp_path):
    data = tmp_path / "crops"
    data.mkdir()
    Image.new("RGB", (20, 20), "black").save(data / "page.png")
    records = [
        CropRecord(
            "p", "page.png", "पहला", ("hi",), "printed", "page", "pages", "train", ((0, 0, 5, 5),)
        ),
        CropRecord("d", "page.png", "dev", ("hi",), "printed", "page", "pages", "dev"),
    ]
    write_jsonl(data / "records.jsonl", records)
    source = dict(name="pages", task="crop_ocr", path=str(data))
    raw = dict(
        name="t", train=dict(seed=1), data=dict(sources=[source]), eval=dict(sources=[source])
    )
    out = tmp_path / "out"
    assert export(raw, out, 5) == 2
    masked = Image.open(out / "train/pages/0_input.png")
    assert masked.getpixel((2, 2)) == (0, 0, 0) and masked.getpixel((10, 10)) == (255, 255, 255)
    assert (out / "train/pages/0_boxes.jpg").exists()
    assert (out / "train/pages/0_target.txt").read_text(encoding="utf-8") == "पहला"
    assert not (out / "dev/pages/0_boxes.jpg").exists()
    assert "पहला" in (out / "index.html").read_text(encoding="utf-8")
