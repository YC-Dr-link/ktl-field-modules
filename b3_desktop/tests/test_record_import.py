import pytest

from b3_controller.service import ExamController
from b3_cropper.contracts import DeviceRecord
from b3_device_db.repository import DatabaseError, SQLiteDeviceRepository


def test_reviewed_import_and_partial_retry(tmp_path):
    fake = tmp_path / "synthetic.pdf"
    fake.write_bytes(b"test double")
    record = DeviceRecord("SER", "M", "Device", "", "", "", "")
    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        manual = repo.create_equipment("STICKER")
        class Cropper:
            def record_page_count(self, source):
                return 2
        class Controller(ExamController):
            def preview_record_page(self, source, page_index, *, confirmed_serial=None):
                if page_index == 1:
                    raise ValueError("unreadable page")
                return {"status": "existing_candidate", "record": record}
        controller = Controller(cropper=Cropper(), repo=repo, ocr=None, vision=None, masker=None, exporter=None)
        first, second = controller.preview_record_files([fake])
        assert first["status"] == "existing_candidate" and second["status"] == "failed"
        page = controller.confirm_record_page(first["file_sha"], 0, record, ["2024-01-01"],
                                        equipment_id=manual["equipment_id"])
        assert controller.imported_record_page(first["file_sha"],0)==page
        assert controller.equipment_record_pages(manual["equipment_id"])==[page]
        assert controller.record_candidates("SER")==[manual["equipment_id"]]
        assert list(controller.preview_record_files([fake]))[0]["status"] == "already_imported"
        assert repo.confirm_record_page(first["file_sha"], 0, record, ["2024-01-01"])["id"] == page["id"]
        with pytest.raises(DatabaseError) as exc:
            repo.confirm_record_page(first["file_sha"], 0, record, [])
        assert exc.value.code == "PAGE_REVISION_CONFLICT"
        with pytest.raises(DatabaseError, match="Confirm which"):
            repo.confirm_record_page("a"*64, 0, record, [])
        later = repo.confirm_record_page("a"*64, 0, record, ["2025-01-01"], equipment_id=manual["equipment_id"])
        assert later["id"] != page["id"] and repo.record_candidates("SER") == [manual["equipment_id"]]
        assert [r["id"] for r in repo.equipment_record_pages(manual["equipment_id"])] == [page["id"], later["id"]]


def test_operator_links_both_record_owners_and_searches_manufacturer_serial(tmp_path):
    rec = DeviceRecord("SER", "M", "test", "", "", "", "")
    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        target = repo.create_equipment("TAG")["equipment_id"]
        repo.confirm_record_page("a"*64, 0, rec, [], equipment_id=target)
        assert repo.search_equipment("SER")[0]["manufacturer_serial"] == "SER"
        repo.register_device(rec, [])
        source = next(r["equipment_id"] for r in repo.search_equipment("SER") if r["legacy_id"])
        repo.confirm_record_page("b"*64, 1, rec, [], equipment_id=source)
        assert set(repo.record_candidates("SER")) == {source, target}
        repo.link_b3_equipment(target, source, expected_serial="SER", expected_sticker="TAG")
        assert repo.record_candidates("SER") == [target]
        assert len(repo.equipment_record_pages(source)) == len(repo.equipment_record_pages(target)) == 2
        assert repo.confirm_record_page("b"*64, 1, rec, [], equipment_id=source)["equipment_id"] == target


def test_new_multi_page_scan_proposes_without_writing_device(tmp_path):
    from PIL import Image
    from conftest import SIZE
    from test_controller_e2e import DEVICE, write_scan
    from b3_cropper import doc_cropper

    path = tmp_path / "mixed.pdf"
    scan = write_scan(tmp_path / "synthetic.png", DEVICE)
    with Image.open(scan) as table:
        Image.new("RGB", SIZE, "white").save(path, save_all=True, append_images=[table],
                                             resolution=200, quality=98, subsampling=0)
    class OCR:
        def read_crops(self, crops, only=None, exclude=None):
            return {c.field_key: (getattr(DEVICE, c.field_key, ""), "auto") for c in crops
                    if (only is None or c.field_key in only) and c.field_key not in (exclude or set())}
    class Vision:
        def read_past_dates(self, crop):
            return [("2024-04-01", "auto")]
        def read_field_crop(self, crop, name):
            return (getattr(DEVICE, name, ""), "auto")
    with SQLiteDeviceRepository(tmp_path / "index.sqlite") as repo:
        svc = ExamController(cropper=doc_cropper, ocr=OCR(), vision=Vision(), repo=repo,
                             masker=None, exporter=None)
        blank, found = svc.preview_record_files([path])
        assert blank["status"] == "not_record" and found["status"] == "new_candidate"
        assert found["record"].serial_no == DEVICE.serial_no and not repo.search_equipment()
        corrected = svc.preview_record_page(path, 1, confirmed_serial="REVIEWED")
        assert corrected["record"].serial_no == "REVIEWED"
        iterator = svc.preview_record_files([path])
        original = next(iterator)
        path.write_bytes(b"replacement")
        remaining = list(iterator)
        assert remaining[0]["record"].serial_no == DEVICE.serial_no
        assert remaining[0]["file_sha"] == original["file_sha"]
        with pytest.raises(Exception, match="changed document"):
            svc.preview_record_page(path, 1, confirmed_serial="REVIEWED", expected_sha=original["file_sha"])


def test_record_identity_change_invalidates_link_and_preserves_original_page(tmp_path):
    from dataclasses import replace
    rec = DeviceRecord("X","M","meter","","","","")
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        ctl = ExamController(repo=repo,cropper=None,ocr=None,masker=None,vision=None,exporter=None)
        target = ctl.create_equipment("TAG")
        legacy = ctl.confirm_device(replace(rec,serial_no="S"), [])
        eid = target["equipment_id"]
        link = dict(expected_sticker="TAG", expected_serial="S", expected_revision=target["identity_revision"],
                    expected_b3_revision=legacy.edit_revision)
        page = ctl.confirm_record_page("a"*64,0,rec,[],equipment_id=eid)
        with pytest.raises(DatabaseError) as stale:
            ctl.link_b3_equipment(eid,legacy.edit_equipment_id,**link)
        assert stale.value.code == "STALE_EQUIPMENT"
        rev = ctl.equipment_detail(eid)["identity_revision"]
        with pytest.raises(DatabaseError) as conflict:
            ctl.link_b3_equipment(eid,legacy.edit_equipment_id,**dict(link,expected_revision=rev))
        assert conflict.value.code == "EQUIPMENT_SERIAL_CONFLICT"
        ctl.update_serial("X","S",equipment_id=eid,expected_revision=rev)
        assert ctl.record_candidates("X") == [] and ctl.search_equipment("X") == []
        assert set(ctl.record_candidates("S")) == {eid,legacy.edit_equipment_id}
        assert ctl.confirm_record_page("a"*64,0,rec,[],equipment_id=eid) == page
        assert ctl.equipment_record_pages(eid)[0]["serial"] == "X"
        fresh = ctl.equipment_detail(eid)
        assert fresh["manufacturer_serial"]=="S" and fresh["identity_revision"]==rev+1
        merged = ctl.link_b3_equipment(eid,legacy.edit_equipment_id,**dict(link,expected_revision=rev+1))
        assert merged["manufacturer_serial"]=="S" and ctl.record_candidates("S")==[eid]


def test_tag_only_equipment_gets_missing_display_fields_from_earliest_confirmed_page(tmp_path):
    from dataclasses import replace
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        ctl = ExamController(repo=repo,cropper=None,ocr=None,masker=None,vision=None,exporter=None)
        eid = ctl.create_equipment("TAG",name="")["equipment_id"]
        record = DeviceRecord("S","Model A","Name A","","","","")
        ctl.confirm_record_page("1"*64,0,record,[],equipment_id=eid)
        ctl.confirm_record_page("2"*64,0,replace(record,model_code="B",device_name="Name B"),[],equipment_id=eid)
        assert (ctl.equipment_detail(eid)["model"],ctl.equipment_detail(eid)["name"]) == ("Model A","Name A")
        assert ctl.search_equipment("Model A")[0]["equipment_id"]==eid
        other = ctl.create_equipment("TAG2",model="Manual")["equipment_id"]
        ctl.confirm_record_page("3"*64,0,replace(record,serial_no="T"),[],equipment_id=other)
        assert ctl.equipment_detail(other)["model"]=="Manual" and ctl.equipment_detail(other)["name"]=="Name A"


def test_confirmed_page_model_stays_searchable_after_first_template_link(tmp_path):
    from dataclasses import replace
    from b3_cropper.contracts import TemplateFieldSpec, TemplateSpec

    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        ctl = ExamController(repo=repo, cropper=None, ocr=None, masker=None, vision=None, exporter=None)
        device_id = ctl.create_equipment("TAG-1")["equipment_id"]
        record = DeviceRecord("SER-1", "M-319", "Meter", "", "", "", "")
        ctl.confirm_record_page("a" * 64, 0, record, [], equipment_id=device_id)
        assert ctl.equipment_detail(device_id)["model"] == "M-319"

        field = TemplateFieldSpec("value", "Reading", (0.1, 0.2, 0.9, 0.8))
        ctl.save_serial_template("SER-1", TemplateSpec("lcd", fields=(field,)))
        target = ctl.equipment_detail(device_id)
        source, = [row for row in ctl.search_equipment("SER-1") if row["legacy_id"] is not None]
        assert source["model"] == "UNREGISTERED"
        ctl.link_b3_equipment(device_id, source["equipment_id"], expected_sticker="TAG-1",
                              expected_serial="SER-1", expected_revision=target["identity_revision"],
                              expected_b3_revision=source["identity_revision"])
        assert ctl.equipment_detail(device_id)["model"] == "M-319"
        assert [row["equipment_id"] for row in ctl.search_equipment("M-319")] == [device_id]

        ctl.confirm_device(replace(record, model_code="REGISTERED-MODEL"), [])
        assert ctl.equipment_detail(device_id)["model"] == "REGISTERED-MODEL"
        assert ctl.search_equipment("M-319") == []


def test_page_lookup_overlapping_merge_observes_a_single_snapshot(tmp_path,monkeypatch):
    path=tmp_path/"db"
    rec=DeviceRecord("SER","M","name","","","","")
    with SQLiteDeviceRepository(path) as reader, SQLiteDeviceRepository(path) as writer:
        target=reader.create_equipment("T")["equipment_id"]
        reader.register_device(rec,[])
        source=reader.search_equipment("SER")[0]["equipment_id"]
        reader.confirm_record_page("a"*64,0,rec,[],equipment_id=target)
        old=reader.confirm_record_page("b"*64,0,rec,[],equipment_id=source)
        canonical=reader._canonical_equipment_id
        def during_lookup(i):
            found=canonical(i)
            writer.link_b3_equipment(target,source,expected_serial="SER",expected_sticker="T")
            return found
        with monkeypatch.context() as ctx:
            ctx.setattr(reader,"_canonical_equipment_id",during_lookup)
            assert reader.equipment_record_pages(source)==[old]
        assert len(reader.equipment_record_pages(source))==2
