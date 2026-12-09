import pytest

from b3_cropper.contracts import DeviceRecord
from b3_device_db.repository import DatabaseError, SQLiteDeviceRepository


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
