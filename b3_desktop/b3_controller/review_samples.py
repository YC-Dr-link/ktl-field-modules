"""Local-only adapters shared by the desktop reader and B3 LCD sessions."""

import hashlib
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


def prepare_review_field(*, value_index, photo, screen, field, reader_version, source_size,
                         panel_box, field_box, panel_png, field_png, ocr_text, confirmed_text,
                         output_value, review_source, position_reliable, png_size, convert, format_value,
                         b3_chunk_id=None, verify_panel_field=None, capture):
    """Bind the exact images, coordinate system and reviewed texts at the moment of confirmation."""
    if review_source not in ("human_approved", "human_edited"):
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
    if convert not in ("number", "x1000") or format_value(confirmed_text, convert) != output_value:
        raise ValueError("Output value does not match the reviewed screen text and conversion")
    if not _box(panel_box, source_size) or not _box(field_box, png_size(panel_png)):
        return None
    # capture is wired to the reader at composition time. The UI supplies only its selections;
    # hashes of two free-floating submitted PNGs cannot establish source identity.
    if not callable(capture):
        raise ValueError("A reader-owned capture provider is required for training evidence")
    pinned = capture(photo, screen, field)
    digest = pinned["source_sha256"]
    if (not isinstance(digest,str) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest.lower())
            or (len(photo)==64 and all(c in "0123456789abcdef" for c in photo.lower()) and digest.lower()!=photo.lower())
            or (pinned["photo"], pinned["screen"], pinned["field"]) != (photo,screen,field)
            or list(pinned["panel_box"]) != list(panel_box) or list(pinned["field_box"]) != list(field_box)
            or list(pinned["source_size"]) != list(source_size)
            or pinned["panel_png"] != panel_png or pinned["field_png"] != field_png):
        raise ValueError("Submitted evidence differs from reader source capture")
    crop_size = png_size(field_png)
    if b3_chunk_id is None:
        if verify_panel_field is None:
            raise ValueError("Validate the generic reader's field against its source panel")
        verify_panel_field(panel_png, field_box, field_png)
    metadata = dict(reader_version=reader_version, source_size=list(source_size), panel_box=list(panel_box),
                    field_box=list(field_box), field_size=list(crop_size), ocr_text=ocr_text,
                    confirmed_text=confirmed_text, output_value=output_value, review_source=review_source,
                    convert=convert, source_sha256=digest, capture_binding="reader_source_v1")
    if b3_chunk_id is not None:
        if pinned.get("human_decision") is not None:
            # Only a decision from the reader-owned review store, never a flag supplied in sample metadata.
            metadata["human_decision"] = pinned["human_decision"]
        metadata.update(template_revision=pinned["template_revision"], rot_cw=pinned["rot_cw"],
                        lcd_box_ltrb=list(pinned["lcd_box_ltrb"]), b3_chunk_id=b3_chunk_id)
    return dict(photo=photo, screen=screen, field=field, value_index=value_index, metadata=metadata,
                panel_sha=hashlib.sha256(panel_png).hexdigest(), field_sha=hashlib.sha256(field_png).hexdigest(),
                position_reliable=True, b3_chunk_id=b3_chunk_id)


def save_selected_fields(repo, *, inspection, selections, capture, reader_version, png_size,
                         verify_panel_field, format_value):
    """Translate UI decisions to evidence. Replays compare selections to frozen data without reopening photos."""
    if "review_fields" in inspection["results"]:
        raise ValueError("Review descriptors are produced by reader-bound capture")
    policy, existing = repo.review_capture_request(inspection["visit_id"], inspection["request_key"])
    if not policy:
        return repo.save_inspection(**inspection, _capture_policy=False)
    fields, inputs = [], []
    selection_keys = {"photo", "screen", "field", "value_index", "ocr_text", "confirmed_text",
                      "convert", "review_source", "position_reliable"}
    for selection in selections:
        if set(selection) - {"b3_chunk_id"} != selection_keys:
            raise ValueError("Supply only the review selection fields documented for the UI")
        if selection["review_source"] not in ("human_approved", "human_edited") or selection["position_reliable"] is not True:
            continue
        identity = tuple(selection[name] for name in ("photo", "screen", "field"))
        if existing is not None:
            row = next((r for r in existing if (r["photo"], r["screen"], r["field"]) == identity), None)
            if (row is None or row["value_index"] != selection["value_index"]
                    or row.get("b3_chunk_id") != selection.get("b3_chunk_id")
                    or any(row["metadata"][name] != selection[name] for name in
                           ("ocr_text", "confirmed_text", "convert", "review_source"))):
                raise ValueError("Request differs from its original confirmation")
            fields.append(row)
            continue
        if not callable(capture) or not callable(png_size) or not reader_version:
            raise ValueError("Configure the source reader, its version and the PNG renderer before collecting")
        pinned = capture(*identity)
        geometry = {name: pinned[name] for name in ("source_size", "panel_box", "field_box", "panel_png", "field_png")}
        descriptor = prepare_review_field(
            **selection, **geometry, reader_version=reader_version, png_size=png_size, verify_panel_field=verify_panel_field,
            format_value=format_value, output_value=format_value(selection["confirmed_text"], selection["convert"]),
            capture=lambda *_: pinned)
        if descriptor is None:
            raise ValueError("The reader could not verify the selected field position")
        fields.append(descriptor)
        inputs.append((descriptor, pinned["panel_png"], pinned["field_png"]))
    results = {**inspection["results"], "review_fields": fields}
    return repo.save_inspection(**{**inspection, "results": results}, _sample_inputs=inputs, _capture_policy=True)


def save_reviewed_inspection(repo, *, inspection, samples, capture=None):
    """Commit the revision and all eligible images together; supply a replayable sequence of samples."""
    if "review_fields" in inspection["results"]:
        raise ValueError("Review descriptors are produced by reader-bound capture")
    policy, existing = repo.review_capture_request(inspection["visit_id"],inspection["request_key"])
    if not policy:
        return repo.save_inspection(**inspection, _capture_policy=False)
    if existing is not None:
        replay = []
        for args in samples:
            if (args["review_source"] not in ("human_approved","human_edited") or args["position_reliable"] is not True
                    or not _box(args["panel_box"],args["source_size"]) or not _box(args["field_box"],args["png_size"](args["panel_png"]))):
                continue
            row = next((d for d in existing if (d["photo"],d["screen"],d["field"]) ==
                        (args["photo"],args["screen"],args["field"])), None)
            if (row is None or row["value_index"] != args["value_index"]
                    or row.get("b3_chunk_id") != args.get("b3_chunk_id")
                    or any(row[role+"_sha"] != hashlib.sha256(args[role+"_png"]).hexdigest() for role in ("panel","field"))
                    or any(row["metadata"][k] != args[k] for k in
                           ("reader_version","ocr_text","confirmed_text","output_value","convert","review_source"))
                    or any(row["metadata"][k] != list(args[k]) for k in ("source_size","panel_box","field_box"))):
                raise ValueError("Request differs from its original confirmation")
            replay.append(row)
        results = {**inspection["results"], "review_fields": replay}
        return repo.save_inspection(**{**inspection,"results":results}, _capture_policy=True)
    inputs = []
    for args in samples:
        field = prepare_review_field(**args, capture=capture)
        if field is not None:
            inputs.append((field, args["panel_png"], args["field_png"]))
    results = {**inspection["results"], "review_fields": [field for field, _, _ in inputs]}
    return repo.save_inspection(**{**inspection, "results": results}, _sample_inputs=inputs, _capture_policy=True)


def collect_review_sample(repo, *, visit_id, version, **args):
    """Replay capture for a revision whose immutable evidence descriptor already exists."""
    if not repo.ocr_collection_enabled():
        return None
    field = prepare_review_field(**args)
    if field is None:
        return None
    return repo._store_review_sample(visit_id, version, field, args["panel_png"], args["field_png"])


def collect_b3_chunk(repo, *, exam_log_id, chunk_id, visit_id, version, panel_png, png_size, format_value, **compare):
    """Replay B3 evidence using texts from this revision, even when an old B3 chunk supplies its pixels."""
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
    matches = [d for d in visit["snapshot"]["results"].get("review_fields", [])
               if d.get("b3_chunk_id") == chunk_id]
    if len(matches) != 1:
        raise ValueError("This version lacks unambiguous confirmed evidence for the B3 chunk")
    d, = matches
    meta = d["metadata"]
    expected = dict(**meta, value_index=d["value_index"], photo=chunk["source_sha256"], screen=d["screen"],
                    field=chunk["field_key"], position_reliable=d["position_reliable"])
    for name, value in compare.items():
        if isinstance(value, tuple):
            value = list(value)
        if name not in expected or expected[name] != value:
            raise ValueError("Supplied evidence differs from the confirmed revision")
    sample = next((r for r in repo.review_samples(visit_id,version)
                   if (r["photo"],r["screen"],r["field"])==(d["photo"],d["screen"],d["field"])),None)
    if sample is None or not repo.review_sample(sample["id"])["revision_verified"]:
        raise ValueError("Replay requires a previously captured, source-verified B3 sample")
    if hashlib.sha256(panel_png).hexdigest()!=sample["panel_sha"]:
        raise ValueError("Panel differs from the confirmed revision")
    return sample["id"]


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
                if not row["revision_verified"]:
                    raise ValueError("Reconfirm this legacy sample before exporting human training data")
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
