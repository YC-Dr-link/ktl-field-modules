import json
import zipfile
from io import BytesIO

import pytest
from PIL import Image

from b3_controller.review_samples import collect_review_sample, export_review_samples
from b3_cropper.svd_tile import png_size
from b3_device_db.repository import DatabaseError, SQLiteDeviceRepository


def png(size):
    out = BytesIO()
    Image.new("RGB", size, "white").save(out, format="PNG")
    return out.getvalue()


def test_optional_local_sample_roundtrip(tmp_path):
    path = tmp_path / "synthetic.db"
    with SQLiteDeviceRepository(path) as repo:
        owner = repo.create_equipment("TEST")["equipment_id"]
        visit = dict(equipment_id=owner, visit_id="one", expected_version=0, request_key="first",
                     state="confirmed", exam_date="2025-01-01", photos=["p"], record_pages=[], results={"key": "125"})
        repo.save_inspection(**visit)
        args = dict(visit_id="one", version=1, photo="p", screen="lcd", field="key", reader_version="test-1",
                    source_size=(100, 80), panel_box=(1, 1, 81, 61), field_box=(4, 2, 44, 18),
                    panel_png=png((80, 60)), field_png=png((40, 16)), ocr_text=".128", confirmed_text=".125",
                    output_value="125", review_source="human_edited", position_reliable=True, png_size=png_size)
        assert collect_review_sample(repo, **args) is None
        repo.set_ocr_collection(True)
        for changes in ({"review_source": "ai_auto"}, {"field_box": None}, {"position_reliable": False}):
            assert collect_review_sample(repo, **dict(args, **changes)) is None
        assert not repo.review_samples("one", 1)
        first = collect_review_sample(repo, **args)
        assert collect_review_sample(repo, **args) == first
        with pytest.raises(DatabaseError, match="corrections"):
            collect_review_sample(repo, **dict(args, confirmed_text=".124"))
        repo.save_inspection(**dict(visit, request_key="second", expected_version=1, results={"key": "124"}))
        second = collect_review_sample(repo, **dict(args, version=2, confirmed_text=".124", output_value="124"))
        assert second != first
    with SQLiteDeviceRepository(path) as repo:
        repo.set_ocr_collection(False)
        assert repo.review_sample(first)["metadata"]["confirmed_text"] == ".125"
        archive = export_review_samples(repo, [second, second], tmp_path / "selected.zip")
        with zipfile.ZipFile(archive) as file:
            item, = json.loads(file.read("manifest.json"))["samples"]
            assert item["metadata"]["output_value"] == "124"
            assert file.read(item["panel_path"]) == args["panel_png"]
            assert file.read(item["field_path"]) == args["field_png"]
        original = archive.read_bytes()
        with pytest.raises(DatabaseError):
            export_review_samples(repo, [first, 999], archive)
        assert archive.read_bytes() == original and not list(tmp_path.glob("*.tmp"))


def test_b3_confirmed_field_adapter(tmp_path):
    from test_lcd_db import CHUNK, SERIAL, finalize
    from b3_controller.review_samples import collect_b3_chunk

    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        exam_id, _, _ = finalize(repo)
        device, = repo.search_equipment(SERIAL)
        repo.save_inspection(device["equipment_id"], "visit", expected_version=0, request_key="save",
                             state="confirmed", exam_date="2024-02-29", photos=[CHUNK.source_sha256],
                             record_pages=[], results={"b3_exam_log_id": exam_id})
        repo.set_ocr_collection(True)
        chunk, = repo.list_exam_chunks_metadata(exam_id)
        sid = collect_b3_chunk(repo, exam_log_id=exam_id, chunk_id=chunk["id"], visit_id="visit", version=1,
                               screen="synthetic", reader_version="r1", source_size=(100,100),
                               panel_box=(2,3,12,18), field_box=(0,0,1,10), panel_png=png((10,15)),
                               output_value="3", position_reliable=True, png_size=png_size)
        stored = repo.review_sample(sid)
        assert stored["field_png"] == CHUNK.chunk_png_bytes
        assert stored["metadata"]["confirmed_text"] == CHUNK.final_value
