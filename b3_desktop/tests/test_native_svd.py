"""Pixel-level checks on the original-pixel SVD and the two display consumers."""
from dataclasses import replace
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image

from b3_cropper import lcd_processor, svd_tile
from b3_cropper.contracts import CropError, TemplateFieldSpec, TemplateSpec
from conftest import rgb
from test_lcd_cropper_svd import FULL, STAGE1, photo
from test_lcd_pipeline_e2e import PANEL, SERIAL, Transports, make_controller, screen
from b3_device_db import SQLiteDeviceRepository


NAVY = (15, 25, 65)
FIELD = TemplateFieldSpec("v", "Reading", FULL)
TEMPLATE = TemplateSpec("dev", fields=(FIELD,))


@pytest.mark.parametrize("pos", [40, 41])
@pytest.mark.parametrize("bright", [False, True])
def test_single_native_dot_pools_into_exact_display_cell(pos, bright, monkeypatch):
    monkeypatch.setattr(lcd_processor, "_inner_quad", lambda _: None)
    pixels = np.full((176, 176, 3), 20 if bright else 220, np.uint8)
    pixels[pos, pos] = 220 if bright else 20
    chunk, = lcd_processor.slice_template_chunks(photo(pixels), STAGE1, TEMPLATE)
    expected = np.full((88, 88, 3), 255, np.uint8)
    expected[20, 20] = NAVY
    np.testing.assert_array_equal(rgb(chunk.diag_png_bytes), expected)
    np.testing.assert_array_equal(rgb(chunk.chunk_png_bytes), cv2.resize(pixels, (88, 88), interpolation=cv2.INTER_AREA))


def test_competing_grades_use_max_and_keep_one_pixel_stroke(monkeypatch):
    monkeypatch.setattr(lcd_processor, "_inner_quad", lambda _: None)
    # Known bands of sufficient area to exercise percentile normalization.
    native = np.full((176, 176, 3), 220, np.uint8)
    native[:,100:120] = 148
    native[:,120:140] = 84
    native[:,140:] = 20
    native[41, :100] = 148
    native[40, 40], native[41, 41] = 84, 20
    chunk, = lcd_processor.slice_template_chunks(photo(native), STAGE1, TEMPLATE)
    diag = rgb(chunk.diag_png_bytes)
    assert tuple(diag[20,20]) == NAVY
    assert (diag[20,:20] == (255,115,20)).all()
    assert (diag[19:20,:50] == 255).all()
    assert (diag[21:22,:50] == 255).all()


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_small_fallback_uses_pre_enlargement_pixels_and_same_field_edges(angle, monkeypatch):
    monkeypatch.setattr(lcd_processor, "_inner_quad", lambda _: None)
    native = np.full((17, 33, 3), 220, np.uint8)
    native[6:8, 9:11] = 20
    field_box = (.12,.14,.82,.81)
    rotated_input = np.rot90(native, angle//90)
    h,w = rotated_input.shape[:2]
    image = np.pad(rotated_input, ((h,h),(w,w),(0,0)),constant_values=50)
    stage = replace(STAGE1, lcd_box_ltrb=(1/3,1/3,2/3,2/3), rot_cw=angle)
    chunk, = lcd_processor.slice_template_chunks(photo(image), stage,
        replace(TEMPLATE,fields=(replace(FIELD,rel_box=field_box),)))
    # RGB reference is the old two-step display pipeline.
    big = cv2.resize(native,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    x0,y0 = np.floor(np.array(field_box[:2])*[66,34]).astype(int)
    x1,y1 = np.ceil(np.array(field_box[2:])*[66,34]).astype(int)
    out_w = round(88*(x1-x0)/(y1-y0))
    expected_rgb = cv2.resize(big[y0:y1,x0:x1], (out_w,88), interpolation=cv2.INTER_CUBIC)
    np.testing.assert_array_equal(rgb(chunk.chunk_png_bytes), expected_rgb)
    # For each output center, undo the final resize, the integer ROI and the
    # 2x resize. Sample the original native pixels, with no filtering.
    xx = np.floor(((np.arange(out_w)+.5)*(x1-x0)/out_w+x0)/2).astype(int)
    yy = np.floor(((np.arange(88)+.5)*(y1-y0)/88+y0)/2).astype(int)
    expected = np.full(expected_rgb.shape,255,np.uint8)
    expected[native[yy[:,None],xx,0]==20] = NAVY
    np.testing.assert_array_equal(rgb(chunk.diag_png_bytes),expected)


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_quad_inverse_field_mask_center_mapping_and_rgb_reference(angle, monkeypatch):
    # Asymmetric perspective, nonzero padding offset, field strictly inside LCD.
    image = np.full((208,244,3),235,np.uint8)
    # Stage box (.2,.15,.8,.85); padded bounds from floor/ceil in the original frame.
    x0,y0,x1,y1 = 37,19,207,189
    padded = np.rot90(image[y0:y1,x0:x1],-(angle//90)).copy()
    corners = np.float32([(6,8),(159,2),(154,163),(11,151)])
    monkeypatch.setattr(lcd_processor, "_inner_quad", lambda _: corners)
    field_box = (.12,.12,.85,.92)
    # 160x160 canonical display. Real integer cuts are [19:136,19:148].
    H=cv2.getPerspectiveTransform(corners,np.float32([(0,0),(159,0),(159,159),(0,159)]))
    yy,xx=np.indices(padded.shape[:2])
    coords=np.stack((xx,yy),axis=-1).astype(np.float64)
    uv=cv2.perspectiveTransform(coords,H)
    in_field=(uv[:,:,0]>=18.5)&(uv[:,:,0]<135.5)&(uv[:,:,1]>=18.5)&(uv[:,:,1]<147.5)
    # Saturated clutter immediately outside the quadrilateral must not enter PCA.
    padded[~in_field] = (255,0,230)
    points=[(53,52),(71,79),(92,106)]
    for x,y in points: padded[y,x]=20
    selected = []
    classify = lcd_processor.ink_grades

    def capture(pixels, **kwargs):
        selected.append(pixels.copy())
        return classify(pixels, **kwargs)

    monkeypatch.setattr(lcd_processor, "ink_grades", capture)
    image[y0:y1,x0:x1]=np.rot90(padded,angle//90)
    stage=replace(STAGE1,lcd_box_ltrb=(.2,.15,.8,.85),rot_cw=angle)
    tmpl=replace(TEMPLATE,canon_w=80,canon_h=80,fields=(replace(FIELD,rel_box=field_box),))
    chunk,=lcd_processor.slice_template_chunks(photo(image),stage,tmpl)
    actual_pixels, = selected
    np.testing.assert_array_equal(actual_pixels, padded[in_field][:, ::-1])
    assert chunk.flat_source.startswith("quad_")
    flat=cv2.warpPerspective(padded,H,(160,160),flags=cv2.INTER_CUBIC)
    width=round(88*117/129)
    ref=cv2.resize(flat[19:148,19:136],(width,88),interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(rgb(chunk.chunk_png_bytes),ref)
    expected=np.full_like(ref,255)
    for x,y in points:
        u,v=uv[y,x]
        expected[int(np.floor((v-18.5)*88/129)),int(np.floor((u-18.5)*width/117))]=NAVY
    np.testing.assert_array_equal(rgb(chunk.diag_png_bytes),expected)


def test_single_svd_per_field_and_identical_ui_and_vlm_pixels(tmp_path,make_photo,monkeypatch):
    calls=[]
    original=lcd_processor.ink_grades
    def counted(pixels,**kwargs):
        calls.append(len(pixels))
        return original(pixels,**kwargs)
    monkeypatch.setattr(lcd_processor,"ink_grades",counted)
    def unexpected(*args,**kwargs):
        pytest.fail("A precomputed diagnostic was recomputed")
    monkeypatch.setattr(svd_tile,"color_svd_diag_bgr",unexpected)
    tr=Transports()
    tr.photos[0]=screen(flow="12",bam_mass="0.1")
    with SQLiteDeviceRepository(tmp_path/"exam.db") as db:
        c=make_controller(db,tr,render_diag_png=unexpected)
        c.save_serial_template(SERIAL,PANEL)
        s=c.open_lcd_session(SERIAL,[make_photo("20261206110000.jpg",size=(240,160))])
        assert len(calls)==len(PANEL.fields)
        request=tr.gate.call_args.args[0]
        canvas=rgb(request.sheet_png_bytes)
        items=s.active_items()
        cell_width=(canvas.shape[1]-3*14)//2
        for col,item in enumerate(items):
            diagnostic=rgb(item.diag_png_bytes)
            y=14+118
            x=14+col*(cell_width+14)+(cell_width-diagnostic.shape[1])//2
            np.testing.assert_array_equal(canvas[y:y+88,x:x+diagnostic.shape[1]],diagnostic)


@pytest.mark.parametrize("defect", ["width","height","truncated","crc","empty"])
def test_provided_diagnostic_must_be_intact_and_match_display(defect):
    chunk,=lcd_processor.slice_template_chunks(photo(np.full((88,100,3),55,np.uint8)),STAGE1,TEMPLATE)
    data=chunk.diag_png_bytes
    if defect in ("width","height"):
        out=BytesIO()
        Image.new("RGB",(99,88) if defect=="width" else (100,87)).save(out,"PNG")
        data=out.getvalue()
    elif defect=="truncated": data=data[:-1]
    elif defect=="empty": data=b""
    else:
        data=bytearray(data)
        data[data.index(b"IDAT")+4]^=1
        data=bytes(data)
    with pytest.raises(CropError) as error:
        svd_tile.compose_e1_tile_sheets([replace(chunk,diag_png_bytes=data)])
    assert error.value.code=="INVALID_DIAGNOSTIC"


def test_non_88px_legacy_chunk_uses_display_grid_only_when_map_is_absent():
    native = np.full((44, 60, 3), 205, np.uint8)
    native[:, 30:] = 20
    chunk, = lcd_processor.slice_template_chunks(photo(native), STAGE1, TEMPLATE)
    legacy = replace(chunk, chunk_png_bytes=photo(native).clean_png_bytes, diag_png_bytes=None)
    sheet, = svd_tile.compose_e1_tile_sheets([legacy])
    canvas = rgb(sheet.sheet_png_bytes)
    ui = rgb(svd_tile.render_color_svd_diag_png(legacy.chunk_png_bytes))
    left = (canvas.shape[1] - ui.shape[1]) // 2
    np.testing.assert_array_equal(canvas[132:220, left:left+120], ui)
    with pytest.raises(CropError, match="88px"):
        svd_tile.compose_e1_tile_sheets([replace(legacy, diag_png_bytes=chunk.diag_png_bytes)])
