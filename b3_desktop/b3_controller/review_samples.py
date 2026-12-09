"""Local-only adapters shared by the desktop reader and B3 LCD sessions."""

import json
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

def _box(box, bounds=None):
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(type(n) is int for n in box):
        return None
    x, y, right, bottom = box
    if not (0 <= x < right and 0 <= y < bottom):
        return None
    if bounds and (right > bounds[0] or bottom > bounds[1]):
        return None
    return list(box)


def collect_review_sample(repo, *, visit_id, version, photo, screen, field, reader_version,
                          source_size, panel_box, field_box, panel_png, field_png, ocr_text,
                          confirmed_text, output_value, review_source, position_reliable, png_size):
    """Return stable sample ID, or None when disabled/ineligible. Boxes are half-open pixel LTRB."""
    if not repo.ocr_collection_enabled() or review_source not in ("human_approved", "human_edited"):
        return None
    if position_reliable is not True or not _box(panel_box) or not _box(field_box):
        return None
    if not (isinstance(source_size, (list, tuple)) and len(source_size) == 2
            and all(type(n) is int and n > 0 for n in source_size)):
        raise ValueError("Missing source dimensions")
    if not all(isinstance(v, str) and v.strip() for v in (photo, screen, field, reader_version, confirmed_text)):
        raise ValueError("Missing sample identity, reader version or human text")
    if not isinstance(ocr_text, str) or not isinstance(output_value, str):
        raise ValueError("Keep OCR text and converted output as separate strings")
    if not _box(panel_box, source_size) or not _box(field_box, png_size(panel_png)):
        return None
    crop_size = png_size(field_png)
    metadata = dict(reader_version=reader_version, source_size=list(source_size), panel_box=list(panel_box),
                    field_box=list(field_box), field_size=list(crop_size), ocr_text=ocr_text,
                    confirmed_text=confirmed_text, output_value=output_value, review_source=review_source)
    return repo._store_review_sample(visit_id, version, photo, screen, field, panel_png, field_png, metadata)


def collect_b3_chunk(repo, *, exam_log_id, chunk_id, visit_id, version, **evidence):
    """Reuse a confirmed B3 chunk and provenance. Caller supplies the corresponding panel and coordinate frame."""
    if not repo.ocr_collection_enabled():
        return None
    visit = repo.inspection_version(visit_id, version)
    if visit["snapshot"]["results"].get("b3_exam_log_id") != exam_log_id:
        raise ValueError("The inspection revision must reference this B3 exam log")
    owner = repo.equipment_detail(visit["equipment_id"])
    if repo.lcd_exam_device_id(exam_log_id) != owner["legacy_id"]:
        raise ValueError("B3 inspection belongs to a different device")
    chunk = next((c for c in repo.list_exam_chunks_metadata(exam_log_id) if c["id"] == chunk_id), None)
    if chunk is None:
        raise ValueError("Chunk does not belong to the supplied B3 inspection")
    return collect_review_sample(
        repo, visit_id=visit_id, version=version, photo=chunk["source_sha256"], field=chunk["field_key"],
        field_png=repo.get_chunk_png(chunk_id), ocr_text=chunk["ai_raw_value"] or "",
        confirmed_text=chunk["final_value"] or "", review_source=chunk["review_source"], **evidence)


def export_review_samples(repo, sample_ids, out_path):
    """Atomically publish selected immutable samples; repeated IDs produce one manifest row."""
    ids = list(dict.fromkeys(sample_ids))
    if not ids or not all(type(i) is int and i > 0 for i in ids):
        raise ValueError("Select one or more sample IDs")
    path = Path(out_path)
    if path.suffix.lower() != ".zip":
        raise ValueError("Select a .zip output file")
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        staged = Path(temp.name)
    try:
        manifest = []
        written = set()
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED) as archive:
            for sample_id in ids:
                row = repo.review_sample(sample_id)
                for role in ("panel", "field"):
                    image = row.pop(role + "_png")
                    name = "images/" + row[role + "_sha"] + ".png"
                    if name not in written:
                        archive.writestr(name, image)
                        written.add(name)
                    row[role + "_path"] = name
                manifest.append(row)
            archive.writestr("manifest.json", json.dumps({"schema_version": 1, "samples": manifest},
                                                         ensure_ascii=False, indent=2).encode())
        staged.replace(path)
        return path
    finally:
        staged.unlink(missing_ok=True)
