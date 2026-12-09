import pytest

from b3_cropper.contracts import DeviceRecord
from b3_device_db.repository import DatabaseError, SQLiteDeviceRepository


def test_explicit_link_preserves_both_handles_and_rejects_stale_confirmation(tmp_path):
    path = tmp_path / "db"
    with SQLiteDeviceRepository(path) as repo:
        target = repo.create_equipment("TAG-1")["equipment_id"]
        repo.register_device(DeviceRecord("SER-1", "MODEL", "METER", "", "", "", ""), [])
        source = repo.search_equipment("SER-1")[0]["equipment_id"]
        with pytest.raises(DatabaseError, match="Reload"):
            repo.link_b3_equipment(target, source, expected_sticker="other", expected_serial="SER-1")
        assert len(repo.search_equipment()) == 2
        opts = dict(expected_sticker="TAG-1", expected_serial="SER-1")
        assert repo.link_b3_equipment(target, source, **opts)["equipment_id"] == target
        assert repo.link_b3_equipment(target, source, **opts)["manufacturer_serial"] == "SER-1"
    with SQLiteDeviceRepository(path) as repo:
        assert repo.equipment_detail(source) == repo.equipment_detail(target)
        assert [r["equipment_id"] for r in repo.search_equipment()] == [target]
        assert repo.set_equipment_sticker(source, "TAG-2", expected="TAG-1")["equipment_id"] == target


def test_later_link_preserves_every_older_handle(tmp_path):
    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        a = repo.create_equipment(None)["equipment_id"]
        repo.register_device(DeviceRecord("SER", "M", "", "", "", "", ""), [])
        b = repo.search_equipment("SER")[0]["equipment_id"]
        c = repo.create_equipment("TAG")["equipment_id"]
        repo.link_b3_equipment(a, b, expected_sticker=None, expected_serial="SER")
        repo.link_b3_equipment(c, a, expected_sticker="TAG", expected_serial="SER")
        assert [repo.equipment_detail(i)["equipment_id"] for i in (a, b, c)] == [c, c, c]


def test_sticker_revision_detects_aba(tmp_path):
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        d=repo.create_equipment("A")
        e=repo.set_equipment_sticker(d["equipment_id"],"B",expected="A",expected_revision=d["identity_revision"])
        repo.set_equipment_sticker(d["equipment_id"],"A",expected="B",expected_revision=e["identity_revision"])
        with pytest.raises(DatabaseError) as stale:
            repo.set_equipment_sticker(d["equipment_id"],"B",expected="A",expected_revision=d["identity_revision"])
        assert stale.value.code=="STALE_EQUIPMENT" and repo.find_equipment("A")["identity_revision"]==3


def test_serial_and_sticker_are_independent(tmp_path):
    path = tmp_path / "db"
    with SQLiteDeviceRepository(path) as repo:
        repo.register_device(DeviceRecord("SER-A", "MODEL", "METER", "", "", "", ""), [])
        legacy, = repo.search_equipment("SER-A")
        assert legacy["sticker"] is None and repo.find_equipment("SER-A") is None
        device_id = legacy["equipment_id"]
        repo.set_equipment_sticker(device_id, "TAG-A", expected=None)
        repo.set_equipment_sticker(device_id, "TAG-B", expected="TAG-A")
        with pytest.raises(DatabaseError, match="Reload"):
            repo.set_equipment_sticker(device_id, "TAG-C", expected="TAG-A")
        with pytest.raises(DatabaseError, match="assigned"):
            repo.create_equipment("TAG-B")
        assert repo.create_equipment(None)["sticker"] is None
    with SQLiteDeviceRepository(path) as repo:
        assert repo.find_equipment("TAG-B")["equipment_id"] == device_id
        assert repo.find_equipment("TAG-B")["manufacturer_serial"] == "SER-A"


def test_controller_rejects_stale_manufacturer_edit_and_link_after_aba(tmp_path):
    from b3_controller import ExamController
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        ctl=ExamController(repo=repo,cropper=None,ocr=None,masker=None,vision=None,exporter=None)
        target=ctl.create_equipment("TAG")
        repo.register_device(DeviceRecord("SER","M","N","","","",""),[])
        source,=ctl.search_equipment("SER")
        eid,rev=source["equipment_id"],source["identity_revision"]
        ctl.update_serial("SER","SER-NEW",equipment_id=eid,expected_revision=rev)
        ctl.update_serial("SER-NEW","SER")
        assert ctl.equipment_detail(eid)["identity_revision"]==rev+2
        with pytest.raises(DatabaseError) as stale:
            ctl.update_serial("SER","WRONG",equipment_id=eid,expected_revision=rev)
        assert stale.value.code=="STALE_EQUIPMENT"
        opts=dict(expected_serial="SER",expected_sticker="TAG",expected_revision=target["identity_revision"])
        with pytest.raises(DatabaseError) as stale:
            ctl.link_b3_equipment(target["equipment_id"],eid,**opts,expected_b3_revision=rev)
        assert stale.value.code=="STALE_EQUIPMENT"
        merged=ctl.link_b3_equipment(target["equipment_id"],eid,**opts,expected_b3_revision=rev+2)
        assert ctl.find_equipment("TAG")==merged


def test_loaded_device_cannot_register_renamed_or_reused_serial(tmp_path):
    from b3_controller import ExamController
    from dataclasses import replace
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        ctl = ExamController(repo=repo, cropper=None, ocr=None, masker=None, vision=None, exporter=None)
        ctl.confirm_device(DeviceRecord("S","MODEL","Device","","","",""), [])
        old, _ = ctl.prepare_session("S")
        hit, = ctl.search_devices("S")
        assert hit.edit_equipment_id == old.edit_equipment_id and old.edit_revision
        ctl.update_serial("S","X",equipment_id=old.edit_equipment_id,expected_revision=old.edit_revision)
        with pytest.raises(DatabaseError) as stale:
            ctl.confirm_device(replace(old,maker="Old form"), [])
        assert stale.value.code=="STALE_EQUIPMENT" and ctl.prepare_session("S")[0] is None
        ctl.update_serial("X","S")
        with pytest.raises(DatabaseError) as stale:
            ctl.confirm_device(hit, [])
        assert stale.value.code=="STALE_EQUIPMENT"


def test_finalization_replay_snapshot_cannot_register_old_serial(tmp_path):
    from dataclasses import replace
    from b3_controller import ExamController
    from test_lcd_db import finalize, SERIAL
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        ctl = ExamController(repo=repo,cropper=None,ocr=None,masker=None,vision=None,exporter=None)
        ctl.confirm_device(DeviceRecord(SERIAL,"M","name","then","","",""), [])
        device_id = repo.get_device_id(SERIAL)
        log, previous, _ = finalize(repo,expected_device_id=device_id)
        same, repeated_previous, frozen = finalize(repo,expected_device_id=device_id)
        assert (same,repeated_previous,frozen.maker) == (log,previous,"then")
        ctl.update_serial(SERIAL,"X")
        with pytest.raises(DatabaseError) as stale:
            ctl.confirm_device(replace(frozen,maker="later"), [])
        assert stale.value.code=="STALE_EQUIPMENT" and repo.get_by_serial(SERIAL) is None


def test_stale_metadata_only_request_cannot_replace_a_newer_maker(tmp_path):
    from dataclasses import replace
    with SQLiteDeviceRepository(tmp_path/"db") as repo:
        old = repo.register_device(DeviceRecord("S","M","N","A","","",""), [])
        repo.register_device(replace(old,maker="B"), [])
        assert repo.register_device(old,["2024-05-20"]).maker=="B"
        with pytest.raises(DatabaseError) as stale:
            repo.register_device(replace(old,maker="C"), [])
        assert stale.value.code=="STALE_EQUIPMENT"
