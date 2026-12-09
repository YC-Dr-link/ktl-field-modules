import pytest

from b3_device_db.repository import DatabaseError, SQLiteDeviceRepository


def test_correction_replay_and_previous_day(tmp_path):
    path = tmp_path / "synthetic.db"
    with SQLiteDeviceRepository(path) as repo:
        eid = repo.create_equipment("TAG")["equipment_id"]
        args = dict(request_key="draft", expected_version=0, state="draft", exam_date=None,
                    photos=["sha-a"], record_pages=[], results={"ocr": "1.23"})
        repo.save_inspection(eid, "first", **args)
        assert repo.find_equipment("TAG")["has_draft"]
        args.update(request_key="accept", expected_version=1, exam_date="2025-02-03", state="confirmed")
        repo.save_inspection(eid, "first", **args)
        repo.save_inspection(eid, "second", **dict(args, expected_version=0, request_key="other"))
        revised = dict(args, expected_version=2, request_key="fix", exam_date="2025-01-01")
        repo.save_inspection(eid, "first", **revised)
        assert repo.save_inspection(eid, "first", **args)["version"] == 2
        with pytest.raises(DatabaseError, match="Reload"):
            repo.save_inspection(eid, "first", **dict(args, request_key="late"))
    with SQLiteDeviceRepository(path) as repo:
        assert repo.inspection_version("first", 2)["exam_date"] == "2025-02-03"
        assert len(repo.equipment_inspections(eid)) == 2
        assert repo.previous_inspection(eid, "2025-02-03")["date"] == "2025-01-01"
        assert repo.find_equipment("TAG")["recent_exam_date"] == "2025-02-03"
        assert repo.previous_inspection(eid, None)["needs_exam_date"]


def test_revised_legacy_log_does_not_survive_as_old_previous_date(tmp_path):
    from test_lcd_db import SERIAL, finalize

    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        log_id, _, _ = finalize(repo)
        device, = repo.search_equipment(SERIAL)
        eid = device["equipment_id"]
        assert repo.previous_inspection(eid, "2025-01-01")["date"] == "2024-02-29"
        repo.save_inspection(eid, "visit", expected_version=0, request_key="correct",
                             state="confirmed", exam_date="2024-02-01", photos=[], record_pages=[],
                             results={"b3_exam_log_id": log_id})
        assert repo.previous_inspection(eid, "2025-01-01")["date"] == "2024-02-01"
        assert repo.equipment_detail(eid)["recent_exam_date"] == "2024-02-01"


def test_forward_date_correction_self_exclusion_export_and_id_link(tmp_path):
    import csv
    from test_lcd_db import SERIAL, finalize
    from b3_controller import ExamController
    from b3_exporter import CsvTxtExporter

    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        kept = repo.create_equipment("TAG")["equipment_id"]
        log_id, _, _ = finalize(repo)
        old = repo.search_equipment(SERIAL)[0]["equipment_id"]
        assert repo.equipment_inspections(old)[0]["b3_exam_log_id"] == log_id
        args = dict(expected_version=0, request_key="one", state="confirmed", exam_date="2024-03-01",
                    photos=["one.png"], record_pages=[], results={"b3_exam_log_id": log_id,
                    "photo_first": "one.png", "values": ["3"]})
        snap = repo.save_inspection(old, "v", **args)["snapshot"]
        assert snap["previous_exam"]["date"] is None
        assert snap["previous_exam"] == repo.previous_inspection(old, "2024-03-01", exclude_visit="v")
        assert repo.lookup_for_exam(SERIAL)[0].last_exam_date == "2024-03-01"
        repo.link_b3_equipment(kept, old, expected_serial=SERIAL, expected_sticker="TAG")
        assert repo.inspection_version("v", 1)["equipment_id"] == kept
        assert repo.save_inspection(kept, "v", **args)["version"] == 1
        row, = repo.equipment_inspections(kept)
        assert row["visit_id"] == "v" and row["b3_exam_log_id"] == log_id
        snap2 = repo.save_inspection(old, "v", **dict(args, expected_version=1, request_key="two",
                                    results={"photo_first": "one.png", "values": ["4"]}))["snapshot"]
        assert snap2["results"]["b3_exam_log_id"] == log_id
        ctl = ExamController(cropper=None, masker=None, repo=repo, ocr=None, vision=None, exporter=CsvTxtExporter())
        out = ctl.export_inspection_versions([("v", 1), ("v", 2)], tmp_path / "out.csv")
        with out.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
        assert [r[-1] for r in rows] == ["3", "4"]
        assert [r[1] for r in rows] == ["", ""]


def test_registered_dates_survive_revisit_and_search_agrees_with_lookup(tmp_path):
    from b3_cropper.contracts import DeviceRecord
    r = DeviceRecord("MFG","model","name","","","","")
    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        repo.register_device(r, ["2024-01-01","2024-02-01","2024-02-15"])
        eid = repo.search_equipment("MFG")[0]["equipment_id"]
        repo.record_exam("MFG", "2024-03-01", "f.png", ["3"], {})
        assert repo.previous_inspection(eid,"2024-03-01")["date"]=="2024-02-15"
        assert repo.previous_inspection(eid,"2024-02-10")["date"]=="2024-02-01"
        repo.confirm_record_page("a"*64,0,r,["2025-01-04"],equipment_id=eid)
        assert repo.search("MFG")[0].last_exam_date==repo.get_by_serial("MFG").last_exam_date=="2025-01-04"


def test_draft_does_not_hide_legacy_and_linked_export_inherits_original_row(tmp_path):
    import csv
    from test_lcd_db import SERIAL,finalize
    from b3_controller import ExamController
    from b3_exporter import CsvTxtExporter
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        log,_,_=finalize(repo, export_last_exam_date_override="REQ-17")
        eid=repo.search_equipment(SERIAL)[0]["equipment_id"]
        data=dict(equipment_id=eid,visit_id="v",expected_version=0,request_key="draft",exam_date=None,
                  state="draft",photos=[],record_pages=[],results={"b3_exam_log_id":log})
        assert repo.previous_inspection(eid,"2025-01-01",exclude_b3_exam_log_id=log)["date"] is None
        repo.save_inspection(**data)
        assert {r["source"] for r in repo.equipment_inspections(eid)}=={"legacy_exam","inspection"}
        repo.save_inspection(**dict(data,expected_version=1,request_key="confirm",state="confirmed",exam_date="2024-03-01"))
        assert len(repo.equipment_inspections(eid))==1
        ctl=ExamController(cropper=None,ocr=None,repo=repo,masker=None,vision=None,exporter=CsvTxtExporter())
        with ctl.export_inspection_versions([("v",2)],tmp_path/"out.csv").open(encoding="utf-8-sig",newline="") as f:
            row,=csv.reader(f)
            assert row[:2]==["synthetic.png","REQ-17"] and row[-1]=="3"

def test_first_log_confirmation_freezes_origin_over_unlinked_draft(tmp_path):
    import csv
    from test_lcd_db import CHUNK,SERIAL,finalize
    from b3_cropper.contracts import DeviceRecord
    from b3_controller import ExamController
    from b3_exporter import CsvTxtExporter
    from dataclasses import replace
    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        repo.register_device(DeviceRecord(SERIAL,"M","N","Maker","NO","",""),["2024-01-10"])
        eid=repo.search_equipment(SERIAL)[0]["equipment_id"]
        visit=dict(equipment_id=eid,visit_id="v",expected_version=0,request_key="draft",state="draft",
                   exam_date=None,photos=["photo"],record_pages=[],results={"values":["3"],"photo_first":"draft.png"})
        repo.save_inspection(**visit)
        log,_,_=finalize(repo,exam_date="2024-03-01",chunks=(replace(CHUNK,final_value="4"),),
                         formatted_values=("4",),photo_first="final.png")
        repo.confirm_record_page("a"*64,0,DeviceRecord(SERIAL,"M","N","Other","DIFF","",""),
                                 ["2024-02-20"],equipment_id=eid)
        frozen=repo.save_inspection(**dict(visit,expected_version=1,request_key="link",state="confirmed",
                                exam_date="2024-03-01",results={"b3_exam_log_id":log}))["snapshot"]
        assert frozen["previous_exam"]["date"]=="2024-02-20"
        ctl=ExamController(cropper=None,ocr=None,repo=repo,masker=None,vision=None,exporter=CsvTxtExporter())
        with ctl.export_inspection_versions([("v",2)],tmp_path/"out.csv").open(encoding="utf-8-sig",newline="") as f:
            assert next(csv.reader(f))==["final.png","2024-01-10","NO","Maker",SERIAL,"4"]


def test_metadata_edit_after_correction_does_not_restore_superseded_dates(tmp_path):
    from dataclasses import replace
    from test_lcd_db import SERIAL,finalize
    path=tmp_path/"db"
    with SQLiteDeviceRepository(path) as repo:
        log,_,_=finalize(repo)
        eid=repo.search_equipment(SERIAL)[0]["equipment_id"]
        repo.save_inspection(eid,"v",expected_version=0,request_key="first",state="confirmed",
                             exam_date="2024-02-01",photos=[],record_pages=[],results={"b3_exam_log_id":log})
        corrected=repo.get_by_serial(SERIAL)
        assert corrected.first_exam_date==corrected.last_exam_date=="2024-02-01"
        repo.register_device(replace(corrected,maker="new"),[])
        repo.save_inspection(eid,"v",expected_version=1,request_key="second",state="confirmed",
                             exam_date="2024-01-01",photos=[],record_pages=[],results={})
    with SQLiteDeviceRepository(path) as repo:
        assert repo.get_by_serial(SERIAL).first_exam_date==repo.previous_inspection(eid,"2024-03-01")["date"]=="2024-01-01"


def test_sticker_only_export_leaves_unverified_manufacturer_serial_blank(tmp_path):
    import csv
    from b3_controller import ExamController
    from b3_exporter import CsvTxtExporter
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        eid=repo.create_equipment("TAG-ONLY")["equipment_id"]
        repo.save_inspection(eid,"v",expected_version=0,request_key="k",state="confirmed",exam_date="2024-01-01",
                             photos=["one"],record_pages=[],results={"values":["4"],"photo_first":"one"})
        ctl=ExamController(cropper=None,ocr=None,repo=repo,masker=None,vision=None,exporter=CsvTxtExporter())
        with ctl.export_inspection_versions([("v",1)],tmp_path/"out.csv").open(encoding="utf-8-sig",newline="") as f:
            row,=csv.reader(f)
            assert row[4]=="" and row[-1]=="4"


def test_general_photo_reexport_preserves_original_override(tmp_path):
    from b3_cropper.contracts import ConfirmedPhotoExam,DeviceRecord
    from b3_controller import ControllerError,ExamController
    from b3_exporter import CsvTxtExporter
    import csv
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        repo.register_device(DeviceRecord("SER","M","N","Maker","NO","",""),[])
        exam=ConfirmedPhotoExam("SER","2024-03-01","first.png",("4",),{"first.png":"abc"},"REQ-17",())
        repo.export_photo_batch([exam],lambda rows:tmp_path/"original.csv",retry_key="one")
        eid=repo.search_equipment("SER")[0]["equipment_id"]; log=repo.equipment_inspections(eid)[0]["b3_exam_log_id"]
        data=dict(expected_version=0,request_key="link",state="confirmed",exam_date="2024-03-01",
                  photos=[],record_pages=[],results={"b3_exam_log_id":log})
        repo.save_inspection(eid,"v",**data)
        ctl=ExamController(cropper=None,ocr=None,repo=repo,masker=None,vision=None,exporter=CsvTxtExporter())
        with ctl.export_inspection_versions([("v",1)],tmp_path/"out.csv").open(encoding="utf-8-sig",newline="") as f:
            assert next(csv.reader(f))==["first.png","REQ-17","NO","Maker","SER","4"]
        # Old general photo rows lack immutable export metadata. Bind for search only.
        with repo._db:
            repo._db.execute("UPDATE exam_logs SET export_snapshot_json=NULL WHERE id=?",(log,))
        repo.save_inspection(eid,"v",**dict(data,expected_version=1,request_key="new"))
        with pytest.raises(ControllerError) as error:
            ctl.export_inspection_versions([("v",2)],tmp_path/"unsafe.csv")
        assert error.value.code=="MISSING_EXPORT_SNAPSHOT"


def test_old_device_edit_and_retry_cannot_revive_discarded_revision_date(tmp_path):
    from dataclasses import replace
    from b3_controller import ExamController
    from b3_cropper.contracts import DeviceRecord
    path=tmp_path/"db"
    with SQLiteDeviceRepository(path) as repo:
        ctl=ExamController(cropper=None,ocr=None,repo=repo,masker=None,vision=None,exporter=None)
        repo.register_device(DeviceRecord("SER","M","N","","","",""),[])
        eid=ctl.search_equipment("SER")[0]["equipment_id"]
        base=dict(expected_version=0,request_key="one",state="confirmed",exam_date="2024-05-20",
                  photos=[],record_pages=[],results={"photo_first":"file.png","values":["3"]})
        ctl.save_inspection(eid,"v",**base)
        stale_metadata=replace(ctl.prepare_session("SER")[0],maker="updated")
        ctl.save_inspection(eid,"v",**dict(base,expected_version=1,request_key="two",exam_date="2024-05-10"))
        for _ in range(2):
            updated=ctl.confirm_device(stale_metadata,[])
            assert updated.first_exam_date==updated.last_exam_date=="2024-05-10"
        assert repo.ensure_device("SER")==ctl.resolve_exam_target("SER").record==updated
        assert ctl.inspection_version("v")["version"]==2 and len(ctl.equipment_inspections(eid))==1
        assert ctl.previous_inspection(eid,"2024-06-01")["date"]=="2024-05-10"
        assert repo._db.execute("SELECT count(*) FROM field_registered_dates WHERE day='2024-05-20'").fetchone()[0]==0
        ctl.confirm_device(stale_metadata,["2024-05-20"])  # an independent, explicitly confirmed observation
        assert ctl.previous_inspection(eid,"2024-06-01")["date"]=="2024-05-20"


def test_metadata_before_first_revision_cannot_copy_cached_interior_exam_date(tmp_path):
    from dataclasses import replace
    from b3_controller import ExamController
    from b3_cropper.contracts import DeviceRecord
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        ctl = ExamController(cropper=None,ocr=None,repo=repo,masker=None,vision=None,exporter=None)
        record = ctl.confirm_device(DeviceRecord("S","M","N","","","",""), [])
        eid = record.edit_equipment_id
        repo.record_exam("S","2024-05-20","p",["1"],{})
        old, _ = ctl.prepare_session("S")
        log, = ctl.equipment_inspections(eid)
        repo.record_exam("S","2024-05-01","p",["1"],{})
        repo.record_exam("S","2024-06-01","p",["1"],{})
        ctl.confirm_device(replace(old,maker="New"), [])
        ctl.save_inspection(eid,"v",expected_version=0,request_key="correct",state="confirmed",exam_date="2024-05-10",
                            photos=["p"],record_pages=[],results={"b3_exam_log_id":log["b3_exam_log_id"]})
        assert ctl.previous_inspection(eid,"2024-05-25")["date"]=="2024-05-10"
        assert ctl.confirm_device(old,["2024-05-20"]).maker=="New"
        assert ctl.previous_inspection(eid,"2024-05-25")["date"]=="2024-05-20"


def test_unlinked_date_only_revision_preserves_frozen_csv_but_recomputes_candidate(tmp_path):
    import csv
    from dataclasses import replace
    from b3_controller import ExamController
    from b3_cropper.contracts import DeviceRecord
    from b3_exporter import CsvTxtExporter
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        ctl = ExamController(cropper=None,ocr=None,repo=repo,masker=None,vision=None,exporter=CsvTxtExporter())
        record = ctl.confirm_device(DeviceRecord("S","M","N","Maker A","No A","",""), ["2025-01-10"])
        visit = dict(equipment_id=record.edit_equipment_id,visit_id="v",expected_version=0,request_key="one",
                     state="confirmed",exam_date="2025-03-01",photos=["p"],record_pages=[],
                     results={"values":["4"],"photo_first":"first.png"})
        ctl.save_inspection(**visit)
        ctl.confirm_device(replace(record,maker="Maker B",approval_no="No B"), ["2025-02-20"])
        corrected = ctl.save_inspection(**dict(visit,expected_version=1,request_key="two",
                                              exam_date="2025-03-02",results={}))
        assert corrected["snapshot"]["previous_exam"]["date"]=="2025-02-20"
        with ctl.export_inspection_versions([("v",1),("v",2)],tmp_path/"both.csv").open(encoding="utf-8-sig",newline="") as f:
            assert list(csv.reader(f))==[["first.png","2025-01-10","No A","Maker A","S","4"]]*2
        ctl.save_inspection(**dict(visit,expected_version=2,request_key="three",results={"previous_override":"2025-02-20"}))
        with ctl.export_inspection_versions([("v",3)],tmp_path/"corrected.csv").open(encoding="utf-8-sig",newline="") as f:
            assert next(csv.reader(f))[1:4]==["2025-02-20","No A","Maker A"]


def test_confirmed_link_accepts_new_document_for_subsequent_reprints(tmp_path):
    import csv
    from dataclasses import replace
    from b3_controller import ExamController
    from b3_cropper.contracts import DeviceRecord
    from b3_exporter import CsvTxtExporter
    from test_lcd_db import finalize, SERIAL
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        ctl = ExamController(cropper=None,ocr=None,repo=repo,masker=None,vision=None,exporter=CsvTxtExporter())
        master = DeviceRecord(SERIAL,"M","Name","Maker A","No A","","")
        eid = ctl.confirm_device(master,[]).edit_equipment_id
        log, _, _ = finalize(repo)
        p1 = ctl.confirm_record_page("a"*64,0,master,[],equipment_id=eid)["id"]
        exam = dict(equipment_id=eid,visit_id="v",expected_version=0,request_key="first",state="confirmed",
                    exam_date="2025-03-01",photos=["p"],record_pages=[p1],results={"b3_exam_log_id":log})
        ctl.save_inspection(**exam)
        p2 = ctl.confirm_record_page("b"*64,0,replace(master,maker="Maker B",approval_no="No B"),[],equipment_id=eid)["id"]
        updated = dict(exam,expected_version=1,request_key="second",record_pages=[p2],results={})
        ctl.save_inspection(**updated)
        ctl.save_inspection(**dict(updated,expected_version=2,request_key="third",exam_date="2025-03-03"))
        with ctl.export_inspection_versions([("v",1),("v",2),("v",3)],tmp_path/"rows.csv").open(encoding="utf-8-sig",newline="") as f:
            original, corrected, date_only = list(csv.reader(f))
        assert original[2:4]==["No A","Maker A"] and corrected[2:4]==["No B","Maker B"]
        assert original[:2]==corrected[:2] and original[4:]==corrected[4:] and corrected==date_only


def test_fresh_registration_and_intentional_copy_preserve_only_offered_dates(tmp_path):
    from dataclasses import replace
    from b3_cropper.contracts import DeviceRecord
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        raw = DeviceRecord("S","M","Name","","","","")
        repo.register_device(raw, [])
        repo.register_device(replace(raw, first_exam_date="2020-01-01",last_exam_date="2021-01-01"), [])
        source = repo.get_by_serial("S")
        assert (source.first_exam_date,source.last_exam_date)==("2020-01-01","2021-01-01")
        changed = replace(source,serial_no="T",first_exam_date="2024-01-01",last_exam_date="2024-02-01")
        copied = repo.register_device(changed, [])
        assert (copied.first_exam_date,copied.last_exam_date)==("2024-01-01","2024-02-01")
        assert repo.register_device(replace(source,serial_no="U"), []).first_exam_date is None
        explicit = repo.register_device(replace(source,serial_no="V"), ["2020-01-01"])
        assert explicit.first_exam_date==explicit.last_exam_date=="2020-01-01"
