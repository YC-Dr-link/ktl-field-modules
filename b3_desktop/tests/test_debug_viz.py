"""Debug exports remain pixel-identical when only text cleanup options change."""

import json
import os
from pathlib import Path
import subprocess
import sys

from b3_cropper import doc_cropper, save_preset
from b3_cropper.debug_viz import save_debug


def test_cli_strip_options_preserve_exported_pngs(tmp_path, save_record):
    source = save_record()
    baseline = tmp_path / "기본"
    save_debug(source, baseline)

    builtin = Path(doc_cropper.__file__).with_name("presets") / "doc_ktl_record.json"
    config = json.loads(builtin.read_text(encoding="utf-8"))
    config["preset_id"] = "debug_form"
    for crop in config["tables"]["top"]["crops"]:
        crop.update(strip_prefix="No.", strip_suffix="원")
    preset = save_preset(config, tmp_path)
    output = tmp_path / "옵션"
    project_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-m", "b3_cropper.debug_viz", str(source), str(output), "--preset", str(preset)],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(project_root)}, check=True, capture_output=True,
    )
    expected = {p.relative_to(baseline): p.read_bytes() for p in baseline.rglob("*.png")}
    assert Path("page_000/overlay.png") in expected and len(expected) == 9
    assert {p.relative_to(output): p.read_bytes() for p in output.rglob("*.png")} == expected
