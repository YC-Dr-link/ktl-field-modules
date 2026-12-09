import json
import zipfile
from io import BytesIO
import hashlib
from dataclasses import replace
from functools import partial

import pytest
from PIL import Image

from b3_controller.review_samples import (collect_review_sample, collect_b3_chunk, export_review_samples,
                                           prepare_review_field, save_reviewed_inspection)
from b3_cropper.svd_tile import png_size, verify_panel_field, capture_source_rectangles
from b3_cropper.lcd_processor import capture_review_pixels
from b3_cropper.contracts import SafeImage, Stage1Result
from b3_exporter.writer import format_value
from b3_exporter.writer import CsvTxtExporter
from b3_controller.service import ExamController
from b3_cropper import svd_tile
from b3_device_db.repository import DatabaseError, SQLiteDeviceRepository


def png(size, color="white"):
    out = BytesIO()
    Image.new("RGB", size, color).save(out, format="PNG")
    return out.getvalue()


def generic_capture(photo, screen, field):
    return capture_source_rectangles(photo, png((100,80)), screen, field, (1,1,81,61), (4,2,44,18))


def field(**overrides):
    return dict(dict(value_index=0, photo="p", screen="lcd", field="key", reader_version="test-1",
                     source_size=(100,80), panel_box=(1,1,81,61), field_box=(4,2,44,18),
                     panel_png=png((80,60)), field_png=png((40,16)), ocr_text=".128", confirmed_text=".125",
                     output_value="125", review_source="human_edited", position_reliable=True,
                     png_size=png_size, convert="x1000", format_value=format_value,
                     verify_panel_field=verify_panel_field), **overrides)


def test_optional_local_sample_roundtrip(tmp_path):
    path = tmp_path / "synthetic.db"
    with SQLiteDeviceRepository(path) as repo:
        eid = repo.create_equipment("TEST")["equipment_id"]
        visit = dict(equipment_id=eid, visit_id="one", expected_version=0, request_key="first",
                     state="confirmed", exam_date="2025-01-01", photos=["p"], record_pages=[],
                     results={"photo_first":"p", "values":["125"]})
        a = field()
        save = partial(save_reviewed_inspection,repo,capture=generic_capture)
        collect = partial(collect_review_sample,repo,capture=generic_capture)
        save( inspection=visit, samples=[a])
        assert not repo.review_samples("one",1)
        assert collect( visit_id="one", version=1, **a) is None
        repo.set_ocr_collection(True)
        assert save(inspection=visit,samples=[a])["version"]==1
        visit.update(expected_version=1, request_key="second")
        for changes in ({"review_source":"ai_auto"}, {"field_box":None}, {"position_reliable":False}):
            assert prepare_review_field(**dict(a,**changes),capture=generic_capture) is None
        save( inspection=visit, samples=[a])
        repo.set_ocr_collection(False)
        assert save(inspection=visit,samples=[a])["version"]==2
        repo.set_ocr_collection(True)
        first = collect(visit_id="one",version=2,**a)
        assert save(inspection=visit,samples=[a])["version"]==2
        with pytest.raises(ValueError, match="conversion"):
            collect(visit_id="one",version=2,**dict(a,confirmed_text=".124"))
        with pytest.raises(ValueError, match="reader source"):
            collect(visit_id="one",version=2,**dict(a,panel_png=png((79,60))))
        wrong = BytesIO()
        Image.new("RGB",(40,16),"black").save(wrong,format="PNG")
        with pytest.raises(ValueError, match="reader source"):
            collect(visit_id="one",version=2,**dict(a,field_png=wrong.getvalue()))
        revised = dict(a,confirmed_text=".124",output_value="124")
        visit.update(expected_version=2,request_key="third",results={"photo_first":"p","values":["124"]})
        save(inspection=visit,samples=[revised])
        second = collect(visit_id="one",version=3,**revised)
        assert second != first
    with SQLiteDeviceRepository(path) as repo:
        repo.set_ocr_collection(False)
        assert repo.review_sample(first)["metadata"]["confirmed_text"] == ".125"
        archive = export_review_samples(repo,[second,second],tmp_path/"selected.zip")
        with zipfile.ZipFile(archive) as file:
            item, = json.loads(file.read("manifest.json"))["samples"]
            assert item["metadata"]["output_value"] == "124"
            assert file.read(item["panel_path"]) == a["panel_png"]
            assert file.read(item["field_path"]) == a["field_png"]
        original = archive.read_bytes()
        with pytest.raises(DatabaseError):
            export_review_samples(repo,[first,999],archive)
        assert archive.read_bytes()==original and not list(tmp_path.glob("*.tmp"))


def test_b3_correction_uses_version_text_not_old_chunk_label(tmp_path):
    from test_lcd_db import CHUNK,SERIAL,TEMPLATE,finalize

    path=tmp_path/"synthetic.db"
    with SQLiteDeviceRepository(path) as repo:
        source=png((100,80)); digest=hashlib.sha256(source).hexdigest()
        photo=SafeImage("synthetic",source,digest)
        reading=Stage1Result(0,TEMPLATE.template_key,lcd_box_ltrb=(.1,.1,.9,.9),status="ok")
        def capture(photo_id,screen,field_key):
            assert photo_id==digest
            return capture_review_pixels(photo,reading,TEMPLATE,field_key)
        geometry=capture(digest,TEMPLATE.template_key,CHUNK.field_key)
        item=replace(CHUNK,source_sha256=digest,rot_cw=0,lcd_box_ltrb=reading.lcd_box_ltrb,
                     chunk_png_bytes=geometry["field_png"])
        exam_id, _, _ = finalize(repo,chunks=(item,),sha256_by_name={"synthetic.png":digest})
        device, = repo.search_equipment(SERIAL)
        repo.set_ocr_collection(True)
        chunk, = repo.list_exam_chunks_metadata(exam_id)
        args=field(photo=digest,screen=TEMPLATE.template_key,field=item.field_key,
                   b3_chunk_id=chunk["id"],source_size=geometry["source_size"],panel_box=geometry["panel_box"],
                   field_box=geometry["field_box"],panel_png=geometry["panel_png"],field_png=geometry["field_png"],
                   ocr_text=item.ai_raw_value,
                   confirmed_text="3",output_value="3",convert="number")
        visit=dict(equipment_id=device["equipment_id"],visit_id="v",state="confirmed",exam_date="2024-02-29",
                   photos=[digest],record_pages=[],expected_version=0,request_key="one",
                   results={"b3_exam_log_id":exam_id,"photo_first":"synthetic.png","values":["3"]})
        save = partial(save_reviewed_inspection,repo,capture=capture)
        with pytest.raises(ValueError,match="reader source"):
            save(inspection=visit,samples=[dict(args,panel_png=png(png_size(args["panel_png"]),"black"))])
        with pytest.raises(ValueError,match="reader source"):
            save(inspection=visit,samples=[dict(args,screen="wrong-screen")])
        with pytest.raises(DatabaseError,match="Review field"):
            save(inspection=dict(visit,results={"b3_exam_log_id":exam_id,"values":["3","3"]}),
                 samples=[args,dict(args,value_index=1)])
        auto_log,_,_=finalize(repo,session_uuid="auto-only",chunks=(replace(item,review_action="auto_confirmed"),),
                              sha256_by_name={"synthetic.png":digest})
        auto_chunk,=repo.list_exam_chunks_metadata(auto_log)
        with pytest.raises(DatabaseError,match="B3 field"):
            save(inspection=dict(visit,results={"b3_exam_log_id":auto_log,"values":["3"]}),
                 samples=[dict(args,b3_chunk_id=auto_chunk["id"],review_source="human_approved")])
        save(inspection=visit,samples=[args])
        corrected=dict(args,confirmed_text="4",output_value="4")
        visit.update(expected_version=1,request_key="two",results={"photo_first":"synthetic.png","values":["4"]})
        save(inspection=visit,samples=[corrected])
        replay=dict(exam_log_id=exam_id,chunk_id=chunk["id"],visit_id="v",version=2,
                    panel_png=args["panel_png"],png_size=png_size,format_value=format_value)
        with pytest.raises(ValueError,match="differs"):
            collect_b3_chunk(repo,**replay,confirmed_text="3")
        sid=collect_b3_chunk(repo,**replay,output_value="4")
        assert repo._db.execute("SELECT length(png),chunk_ref FROM field_ocr_images WHERE chunk_ref IS NOT NULL").fetchone()[:] == (0,chunk["id"])
    with SQLiteDeviceRepository(path) as repo:
        assert repo.review_samples("v",1)[0]["metadata"]["confirmed_text"]=="3"
        row=repo.review_sample(sid)
        assert row["revision_verified"] and row["field_png"]==item.chunk_png_bytes
        assert row["metadata"]["confirmed_text"]==row["metadata"]["output_value"]=="4"
        with zipfile.ZipFile(export_review_samples(repo,[sid],tmp_path/"revised.zip")) as f:
            sample,=json.loads(f.read("manifest.json"))["samples"]
            assert sample["version"]==2 and sample["metadata"]["confirmed_text"]=="4"
        with repo._db:
            repo._db.execute("UPDATE field_ocr_images SET png=? WHERE sha256=?", (png((5,5)),row["panel_sha"]))
        assert not repo.review_sample(sid)["revision_verified"]
        with pytest.raises(ValueError,match="Reconfirm"):
            export_review_samples(repo,[sid],tmp_path/"corrupted.zip")


def test_atomic_confirmation_rejects_unrelated_crop_and_rolls_back_first_sample(tmp_path):
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        eid=repo.create_equipment("TEST")["equipment_id"]
        repo.set_ocr_collection(True)
        visit=dict(equipment_id=eid,visit_id="v",state="confirmed",exam_date="2025-01-01",photos=["p"],
                   record_pages=[],expected_version=0,request_key="create",results={"values":["125","125"]})
        with pytest.raises(DatabaseError,match="B3 field"):
            capture=lambda photo,screen,field:dict(generic_capture(photo,screen,field),template_revision=1,rot_cw=0,lcd_box_ltrb=[0,0,1,1])
            save_reviewed_inspection(repo,inspection=visit,samples=[field(),field(value_index=1,field="other",b3_chunk_id=99)],capture=capture)
        assert repo.equipment_inspections(eid)==[]
        assert repo._db.execute("SELECT count(*) FROM field_ocr_images").fetchone()[0]==0
        assert not repo.review_samples("v",1)


def controller(repo, capture=None):
    return ExamController(cropper=None, ocr=None, repo=repo, masker=None, vision=None, exporter=CsvTxtExporter(),
                          tile_renderer=svd_tile, review_capture=capture, review_reader_version="synthetic-1")


def selection(**changes):
    keys = ("photo", "screen", "field", "value_index", "ocr_text", "confirmed_text",
            "review_source", "position_reliable", "convert")
    source = field()
    return {**{k:source[k] for k in keys}, **changes}


def test_controller_only_review_capture_date_correction_and_replay(tmp_path):
    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        calls = []
        def capture(*args):
            calls.append(args)
            return generic_capture(*args)
        ctl = controller(repo, capture)
        assert not ctl.ocr_collection_enabled()
        equipment_id = ctl.create_equipment("TEST")["equipment_id"]
        visit = dict(equipment_id=equipment_id, visit_id="v", state="confirmed", exam_date="2025-01-01",
                     expected_version=0, request_key="first", photos=["p"], record_pages=[],
                     results={"values":["125"], "photo_first":"first.png"})
        ctl.set_ocr_collection(True)
        a = selection()
        with pytest.raises(ValueError, match="only the review"):
            ctl.save_reviewed_inspection(inspection=visit, samples=[dict(a, human_decision={})])
        v1 = ctl.save_reviewed_inspection(inspection=visit, samples=[a])
        sid, = [r["id"] for r in ctl.review_samples("v", 1)]
        assert ctl.review_sample(sid)["metadata"]["confirmed_text"] == ".125"
        assert ctl.export_review_samples([sid], tmp_path / "review.zip").exists()
        assert ctl.export_inspection_versions([("v", 1)], tmp_path / "initial.csv").exists()
        assert calls == [("p", "lcd", "key")]
        # Restart with no reader available. Stored evidence and the original policy govern retries.
        ctl = controller(repo)
        ctl.set_ocr_collection(False)
        assert ctl.save_reviewed_inspection(inspection=visit, samples=[a]) == v1
        with pytest.raises(ValueError, match="differs"):
            ctl.save_reviewed_inspection(inspection=visit, samples=[dict(a, confirmed_text=".126")])
        ctl.set_ocr_collection(True)
        correction = dict(visit, expected_version=1, request_key="correct-day", exam_date="2025-02-01", results={})
        v2 = ctl.save_reviewed_inspection(inspection=correction)
        assert v2["snapshot"]["results"] == {"values":["125"], "photo_first":"first.png", "review_fields":[]}
        assert ctl.review_samples("v", 2) == []
        for enabled in (False, True):
            ctl.set_ocr_collection(enabled)
            assert ctl.save_reviewed_inspection(inspection=correction) == v2
        assert ctl.inspection_version("v") == v2


def test_b3_opt_in_first_corrected_sample_requires_its_actual_review(tmp_path):
    from test_lcd_db import CHUNK, SERIAL, TEMPLATE, finalize
    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        source = png((100,80))
        photo_id = hashlib.sha256(source).hexdigest()
        photo = SafeImage("synthetic", source, photo_id)
        reading = Stage1Result(0, TEMPLATE.template_key, lcd_box_ltrb=(.1,.1,.9,.9), status="ok")
        captured = capture_review_pixels(photo, reading, TEMPLATE, CHUNK.field_key)
        chunk = replace(CHUNK, source_sha256=photo_id, rot_cw=0, lcd_box_ltrb=reading.lcd_box_ltrb,
                        chunk_png_bytes=captured["field_png"])
        exam_id, _, _ = finalize(repo, chunks=(chunk,), sha256_by_name={"synthetic.png":photo_id})
        ctl = controller(repo, lambda *_: captured)
        device, = ctl.search_equipment(SERIAL)
        stored, = ctl.list_exam_chunks_metadata(exam_id)
        a = selection(photo=photo_id, screen=TEMPLATE.template_key, field=chunk.field_key, b3_chunk_id=stored["id"],
                      ocr_text=chunk.ai_raw_value, confirmed_text="3", convert="number")
        visit = dict(equipment_id=device["equipment_id"], visit_id="v", state="confirmed", exam_date="2024-02-29",
                     photos=[photo_id], record_pages=[], expected_version=0, request_key="create",
                     results={"b3_exam_log_id":exam_id, "values":["3"]})
        ctl.save_reviewed_inspection(inspection=visit, samples=[a])
        ctl.set_ocr_collection(True)
        assert ctl.save_reviewed_inspection(inspection=visit, samples=[a])["version"] == 1
        assert ctl.save_reviewed_inspection(inspection=visit, samples=[])["version"] == 1
        with pytest.raises(DatabaseError) as conflict:
            ctl.save_reviewed_inspection(inspection=dict(visit, exam_date="2024-03-15"), samples=[])
        assert conflict.value.code == "REQUEST_CONFLICT"
        assert ctl.review_samples("v",1) == []
        correction = dict(visit, expected_version=1, request_key="correct", results={"values":["4"]})
        corrected = dict(a, confirmed_text="4")
        v2 = ctl.save_reviewed_inspection(inspection=correction, samples=[corrected])
        assert v2["snapshot"]["results"]["values"] == ["4"] and not ctl.review_samples("v",2)
        captured["human_decision"] = dict(visit_id="v", version=3, confirmed_text="4", review_source="human_edited",
            panel_sha=hashlib.sha256(captured["panel_png"]).hexdigest(), field_sha=hashlib.sha256(captured["field_png"]).hexdigest())
        v3 = ctl.save_reviewed_inspection(inspection=dict(correction, expected_version=2, request_key="review"),
                                          samples=[corrected])
        sample, = ctl.review_samples("v",3)
        assert sample["metadata"]["confirmed_text"] == v3["snapshot"]["results"]["values"][0] == "4"
        correction = dict(visit, expected_version=3, request_key="date-only", exam_date="2024-03-01", results={})
        v4 = ctl.save_reviewed_inspection(inspection=correction)
        assert v4["snapshot"]["results"]["values"] == ["4"] and not ctl.review_samples("v",4)
        ctl.set_ocr_collection(False)
        assert ctl.save_reviewed_inspection(inspection=correction) == v4
