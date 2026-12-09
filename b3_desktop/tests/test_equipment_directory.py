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
