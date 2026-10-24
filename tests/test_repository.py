import sqlite3

import pytest

from src.database.repository import DetectionRow, InspectionRecord, InspectionRepository


@pytest.fixture
def repo(tmp_path):
    return InspectionRepository(tmp_path / "db" / "inspections.db")


def _rec(created="2026-10-25T10:00:00", location="GT Road km 12", dets=None, **kw):
    return InspectionRecord(
        created_at=created, image_path="img.jpg", image_sha256="ab" * 32, image_width=640, image_height=480,
        model_version="best-123456abcdef", model_path="models/detector/best.pt", device="cpu",
        confidence_threshold=0.25, iou_threshold=0.45, location=location, original_filename="road.jpg",
        detections=dets if dets is not None else [
            DetectionRow("D40", "Pothole", 0.9, 1, 2, 30, 40), DetectionRow("D00", "Longitudinal crack", 0.4, 5, 5, 9, 90)],
        **kw)


def test_create_and_get_round_trip(repo):
    iid = repo.create(_rec(notes="wet surface"))
    got = repo.get(iid)
    assert got.id == iid and got.location == "GT Road km 12" and got.notes == "wet surface"
    assert got.detection_count == 2 and got.counts() == {"D40": 1, "D00": 1}
    assert [d.confidence for d in got.detections] == [0.9, 0.4]   # highest first
    assert repo.schema_version() == 1


def test_zero_detections(repo):
    iid = repo.create(_rec(dets=[]))
    assert repo.get(iid).detections == [] and repo.get(iid).counts() == {}


def test_get_missing_returns_none(repo):
    assert repo.get(999) is None


def test_list_filters_and_ordering(repo):
    repo.create(_rec(created="2026-10-20T09:00:00", location="Bahawalpur bypass"))
    repo.create(_rec(created="2026-10-24T09:00:00", location="Multan Road", dets=[]))
    repo.create(_rec(created="2026-10-25T09:00:00", location="Bahawalpur city"))
    assert [r.location for r in repo.list()] == ["Bahawalpur city", "Multan Road", "Bahawalpur bypass"]
    assert len(repo.list(search="Bahawalpur")) == 2
    assert len(repo.list(class_code="D40")) == 2
    assert [r.location for r in repo.list(date_from="2026-10-21", date_to="2026-10-24")] == ["Multan Road"]
    assert len(repo.list(limit=1)) == 1
    assert repo.count() == 3


def test_search_is_parameterised_not_injectable(repo):
    repo.create(_rec())
    assert repo.list(search="' OR '1'='1") == []
    assert repo.list(search="x'); DROP TABLE inspections; --") == []
    assert repo.count() == 1


def test_update_only_user_fields(repo):
    iid = repo.create(_rec())
    assert repo.update_details(iid, "New location", "Engineer to verify")
    got = repo.get(iid)
    assert (got.location, got.notes) == ("New location", "Engineer to verify")
    assert got.detection_count == 2
    assert repo.update_details(12345, "x", "y") is False


def test_delete_cascades_detections(repo):
    iid = repo.create(_rec())
    deleted = repo.delete(iid)
    assert deleted.id == iid and repo.get(iid) is None
    with sqlite3.connect(repo.db_path) as c:
        assert c.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 0
    assert repo.delete(iid) is None


def test_constraints_reject_invalid_values(repo):
    with pytest.raises(sqlite3.IntegrityError):
        repo.create(_rec(dets=[DetectionRow("D00", "x", 1.5, 0, 0, 1, 1)]))
    assert repo.count() == 0  # whole transaction rolled back


def test_reopening_existing_database_keeps_data(repo):
    iid = repo.create(_rec())
    again = InspectionRepository(repo.db_path)
    assert again.get(iid).location == "GT Road km 12"


def test_newer_schema_refused(tmp_path):
    db = tmp_path / "x.db"
    InspectionRepository(db)
    with sqlite3.connect(db) as c:
        c.execute("UPDATE schema_version SET version = 99")
    with pytest.raises(RuntimeError, match="newer"):
        InspectionRepository(db)
