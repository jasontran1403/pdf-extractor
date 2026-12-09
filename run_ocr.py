#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PP-OCRv5 batch runner + viewer builder.

Cách dùng:
    python run_ocr.py                 # xử lý TẤT CẢ *.pdf trong thư mục hiện tại
    python run_ocr.py test1.pdf       # chỉ 1 file
    python run_ocr.py test1.pdf test2.pdf  # một vài file

Kết quả:
    viewer_output/<ten_file>/index.html   -> viewer so sánh cho từng file
    viewer_output/<ten_file>/result.json  -> dữ liệu OCR + thời gian
    viewer_output/<ten_file>/meta.json    -> tóm tắt file (số trang, thời gian)
    viewer_output/index.html              -> trang tổng (bảng tất cả file + thời gian)

Mở viewer_output/index.html bằng trình duyệt để xem.
"""

import os

# -------------------------------
# QUAN TRỌNG: ép Paddle chạy 1 luồng -> tránh segfault trên Mac Apple Silicon.
# Phải đặt TRƯỚC khi import paddle. Đổi "1" thành số lớn hơn nếu máy chạy ổn định.
# -------------------------------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FLAGS_use_mkldnn", "0")

import sys
import json
import time
import html
import glob
from pathlib import Path

# -------------------------------
# Cấu hình model. Chỉ định THẲNG cả det + rec để tránh lỗi segfault và để
# dùng đúng model nhận chữ Latin cho tiếng Việt.
#   - Detection: mobile (nhẹ, ổn định trên Mac). Muốn chính xác hơn & máy chạy ổn
#     thì đổi PADDLE_DET_MODEL=PP-OCRv5_server_det
#   - Recognition: latin_PP-OCRv5_mobile_rec = model cho chữ Latin (tiếng Việt có dấu).
#     Lưu ý: khi đã chỉ định tên model thì tham số lang/ocr_version sẽ bị bỏ qua.
# -------------------------------
# Chọn phiên bản model:
#   PADDLE_VER=v6  (MẶC ĐỊNH, mạnh nhất) -> PP-OCRv6, tốt cho chữ mờ/nghiêng, 50 ngôn ngữ
#       kèm PADDLE_TIER = tiny | small | medium (mặc định medium = chính xác nhất)
#       >>> v6 cần PaddleOCR >= 3.7.0:   pip install -U paddleocr
#       >>> nếu medium bị segfault trên Mac, hạ bậc:  PADDLE_TIER=small
#   PADDLE_VER=v5  -> quay lại PP-OCRv5 mobile_det + latin_mobile_rec (nhẹ, chạy nhanh)
# Vẫn có thể ép thẳng tên model bằng PADDLE_DET_MODEL / PADDLE_REC_MODEL.
VER = os.environ.get("PADDLE_VER", "v6").lower()
TIER = os.environ.get("PADDLE_TIER", "medium").lower()
_DET_OVERRIDE = os.environ.get("PADDLE_DET_MODEL")
_REC_OVERRIDE = os.environ.get("PADDLE_REC_MODEL")

if VER == "v6":
    DET_MODEL = _DET_OVERRIDE or f"PP-OCRv6_{TIER}_det"
    REC_MODEL = _REC_OVERRIDE or f"PP-OCRv6_{TIER}_rec"
else:
    DET_MODEL = _DET_OVERRIDE or "PP-OCRv5_mobile_det"
    REC_MODEL = _REC_OVERRIDE or "latin_PP-OCRv5_mobile_rec"

# Độ phân giải render PDF -> ảnh. 2 = ~144 DPI. Tăng lên 3 cho chữ nhỏ/mờ (nét hơn,
# nhưng chậm hơn và chỉ hữu ích nếu bản scan gốc đủ phân giải).
RENDER_SCALE = float(os.environ.get("PADDLE_RENDER_SCALE", "2"))


def _env_bool(name, default=False):
    return os.environ.get(name, "1" if default else "0").strip().lower() in (
        "1", "true", "yes", "on")


# Chỉnh hướng cho ảnh scan bị XOAY hoặc NGHIÊNG.
#   - doc_orient (xoay cả trang 90/180/270): AN TOÀN cho viewer — PaddleOCR tự ánh xạ
#     tọa độ box ngược về ảnh gốc nên highlight vẫn khớp. -> mặc định BẬT.
#   - textline (xoay từng dòng chữ 0/180): không làm dịch box. -> mặc định BẬT.
#   - unwarp (nắn trang cong/méo bằng UVDoc): trả box theo ảnh ĐÃ NẮN, không khớp ảnh
#     gốc -> HIGHLIGHT BỊ LỆCH. Lợi ích nhỏ với scan gần phẳng. -> mặc định TẮT.
#     Chỉ bật khi trang thực sự cong nhiều (chấp nhận overlay lệch): PADDLE_UNWARP=1
# MẶC ĐỊNH TẮT tự-xoay: OCR xử lý trang NGUYÊN TRẠNG -> chữ ngang gom thành 1 chuỗi
# đúng (vd dãy AWB), không bị bước xoay dòng tách/đảo. Muốn đọc phần nằm nghiêng thì
# xoay bằng nút ⟲/⟳ trong viewer (không đổi dữ liệu OCR).
# File nào bị XOAY/LẬT toàn trang thì bật lại:  PADDLE_ORIENT=1 python run_ocr.py <file>
_ORIENT_ALL = _env_bool("PADDLE_ORIENT", False)
USE_DOC_ORIENT = _env_bool("PADDLE_DOC_ORIENT", _ORIENT_ALL)
USE_TEXTLINE = _env_bool("PADDLE_TEXTLINE", _ORIENT_ALL)
USE_UNWARP = _env_bool("PADDLE_UNWARP", False)

# -------------------------------
# Helpers (không phụ thuộc OCR -> import được để test UI)
# -------------------------------

def to_list(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def extract_result(res):
    data = res.json
    if callable(data):
        data = data()
    if "res" in data:
        data = data["res"]

    texts = data.get("rec_texts", [])
    scores = data.get("rec_scores", [])
    polygons = data.get("rec_polys", [])

    items = []
    for i, (text, polygon) in enumerate(zip(texts, polygons)):
        polygon = to_list(polygon)
        score = float(scores[i]) if i < len(scores) else 0.0
        items.append({
            "id": i,
            "text": str(text),
            "score": score,
            "polygon": polygon,
        })
    return items


def fmt_secs(seconds):
    """Hiển thị thời gian dễ đọc."""
    seconds = float(seconds)
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60:
        return f"{seconds:.2f} s"
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m}m {s:.1f}s"


# -------------------------------
# HTML cho viewer từng file
# -------------------------------

VIEWER_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PP-OCRv5 · __TITLE__</title>
<style>
* { box-sizing: border-box; }
body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    background: #eef1f6;
    color: #242938;
}
header {
    min-height: 56px;
    padding: 8px 20px;
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
    background: #fff;
    border-bottom: 1px solid #e5e7eb;
}
.brand { font-size: 15px; font-weight: 700; color: #315bd6; }
.file-name { font-size: 14px; font-weight: 600; }
.badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 20px;
    background: #eef3ff;
    color: #315bd6;
    font-weight: 600;
}
.badge.time { background: #eafaf0; color: #1b8a4b; }
.badge.gray { background: #f0f2f6; color: #555; }
.badge.model { background: #f3eeff; color: #7c3aed; }
.spacer { flex: 1; }
.toolbar { display: flex; align-items: center; gap: 10px; }
.back-link { font-size: 13px; color: #315bd6; text-decoration: none; }
.back-link:hover { text-decoration: underline; }
button {
    border: 1px solid #d7dbe3;
    border-radius: 7px;
    background: #fff;
    padding: 6px 12px;
    cursor: pointer;
    font-size: 14px;
}
button:hover { background: #f0f3ff; }
button:disabled { opacity: .4; cursor: default; }
#pageInfo { font-size: 13px; min-width: 56px; text-align: center; }

main {
    display: grid;
    grid-template-columns: 1fr 1fr;
    height: calc(100vh - 57px);
}
.panel {
    min-width: 0;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    border-right: 1px solid #e5e7eb;
    background: #fff;
}
.panel:last-child { border-right: none; }
.panel-head {
    min-height: 46px;
    padding: 6px 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    border-bottom: 1px solid #eee;
    font-size: 13px;
    font-weight: 600;
}
.panel-head .right { display: flex; align-items: center; gap: 8px; font-weight: 500; color: #666; }
.pill-group { display: inline-flex; border: 1px solid #d7dbe3; border-radius: 8px; overflow: hidden; }
.pill-group button {
    border: none;
    border-radius: 0;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
    color: #555;
    background: #fff;
}
.pill-group button.active { background: #315bd6; color: #fff; }
.scroll-area { flex: 1; overflow: auto; padding: 18px; background: #f1f3f7; }
.zoomwrap { position: relative; margin: auto; }
.stage {
    position: absolute;
    top: 50%;
    left: 50%;
    transform-origin: center center;
    background: #fff;
    box-shadow: 0 1px 6px #0002;
}
.stage img { display: block; width: 100%; height: 100%; }
.stage.faded img { opacity: .12; }
.stage svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    overflow: visible;
}
.ctrlbar {
    position: sticky;
    bottom: 8px;
    width: max-content;
    margin: 12px auto 0;
    display: flex;
    align-items: center;
    gap: 4px;
    padding: 4px 6px;
    background: #fff;
    border: 1px solid #d7dbe3;
    border-radius: 10px;
    box-shadow: 0 2px 10px #0003;
    z-index: 5;
}
.ctrlbar button { padding: 3px 9px; font-size: 14px; line-height: 1; }
.ctrlbar .zoomlabel {
    min-width: 48px; text-align: center; font-size: 12px;
    color: #315bd6; font-weight: 600; cursor: pointer; user-select: none;
}
.ctrlbar .sep { width: 1px; height: 18px; background: #e2e5ec; margin: 0 2px; }
.hit { fill: transparent; stroke: transparent; pointer-events: all; cursor: pointer; }
.region {
    fill: rgba(65, 105, 225, 0.04);
    stroke: rgba(65, 105, 225, 0.22);
    stroke-width: 1.2;
    vector-effect: non-scaling-stroke;
    pointer-events: all;
    cursor: pointer;
}
.ocr-text {
    fill: #1a1f2b;
    font-family: -apple-system, Arial, sans-serif;
    dominant-baseline: alphabetic;
    pointer-events: none;
    white-space: pre;
}
.region.active, .hit.active {
    fill: rgba(255, 193, 7, 0.30);
    stroke: #f59e0b;
    stroke-width: 2.2;
}
.jsonview { display: none; flex: 1; overflow: auto; background: #0f1220; }
.jsonview pre {
    margin: 0;
    padding: 16px;
    color: #d6e2ff;
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 12px;
    line-height: 1.5;
    white-space: pre;
}
.details {
    min-height: 56px;
    padding: 10px 16px;
    background: #fff;
    border-top: 1px solid #eee;
    font-size: 13px;
}
.details strong { color: #315bd6; }
.details small { color: #777; display: block; margin-top: 4px; }
@media(max-width: 820px) {
    main { grid-template-columns: 1fr; height: auto; }
    .panel { height: 78vh; }
}
</style>
</head>
<body>
<header>
    <span class="brand">PP-OCR Viewer</span>
    <span class="file-name" id="fileName"></span>
    <span class="badge gray" id="sizeBadge"></span>
    <span class="badge" id="pagesBadge"></span>
    <span class="badge model" id="modelBadge"></span>
    <span class="badge time" id="totalTimeBadge"></span>
    <span class="spacer"></span>
    <div class="toolbar">
        <a class="back-link" href="../index.html">← Tất cả file</a>
        <button id="prevBtn" onclick="changePage(-1)">←</button>
        <span id="pageInfo">1 / 1</span>
        <button id="nextBtn" onclick="changePage(1)">→</button>
    </div>
</header>

<main>
    <section class="panel">
        <div class="panel-head">
            <span>Source File</span>
            <span class="right" id="srcTime"></span>
        </div>
        <div class="scroll-area" id="sourceScroll">
            <div class="zoomwrap" id="sourceWrap">
                <div class="stage" id="sourceStage">
                    <img id="sourceImage" alt="source page">
                    <svg id="sourceSvg"></svg>
                </div>
            </div>
            <div class="ctrlbar">
                <button onclick="rotateBy(-90)" title="Xoay trái">⟲</button>
                <div class="sep"></div>
                <button onclick="zoomBy(1/1.2)" title="Thu nhỏ">−</button>
                <span class="zoomlabel" onclick="zoomReset()" title="Về 100% + hết xoay">100%</span>
                <button onclick="zoomBy(1.2)" title="Phóng to">+</button>
                <div class="sep"></div>
                <button onclick="rotateBy(90)" title="Xoay phải">⟳</button>
            </div>
        </div>
    </section>

    <section class="panel">
        <div class="panel-head">
            <span id="modelName">Parsing model</span>
            <span class="right">
                <span class="pill-group">
                    <button id="btnText" class="active" onclick="setView('text')">Text recognition</button>
                    <button id="btnJson" onclick="setView('json')">JSON</button>
                </span>
            </span>
        </div>

        <div class="scroll-area" id="resultScroll">
            <div class="zoomwrap" id="resultWrap">
                <div class="stage faded" id="resultStage">
                    <img id="resultImage" alt="ocr page">
                    <svg id="resultSvg"></svg>
                </div>
            </div>
            <div class="ctrlbar">
                <button onclick="rotateBy(-90)" title="Xoay trái">⟲</button>
                <div class="sep"></div>
                <button onclick="zoomBy(1/1.2)" title="Thu nhỏ">−</button>
                <span class="zoomlabel" onclick="zoomReset()" title="Về 100% + hết xoay">100%</span>
                <button onclick="zoomBy(1.2)" title="Phóng to">+</button>
                <div class="sep"></div>
                <button onclick="rotateBy(90)" title="Xoay phải">⟳</button>
            </div>
        </div>

        <div class="jsonview" id="jsonView"><pre id="jsonPre"></pre></div>

        <div class="details" id="details">Di chuột vào vùng text để xem kết quả OCR.</div>
    </section>
</main>

<script>
const FILE = __FILE_DATA__;
const pages = FILE.pages;

let currentPage = 0;
let view = 'text';
let zoom = 1;        // dùng chung cho cả 2 panel
let rotation = 0;    // độ, bội số của 90

function clampZoom(z) { return Math.min(5, Math.max(0.2, z)); }

function sizeStage(scrollId, wrapId, stageId) {
    const page = pages[currentPage];
    const area = document.getElementById(scrollId);
    const baseW = Math.max(120, area.clientWidth - 36);   // trừ padding
    const aspect = page.height / page.width;
    const sW = baseW * zoom;
    const sH = sW * aspect;
    const rot = ((rotation % 360) + 360) % 360;
    const swap = (rot === 90 || rot === 270);
    const wrap = document.getElementById(wrapId);
    const stage = document.getElementById(stageId);
    wrap.style.width = (swap ? sH : sW) + 'px';
    wrap.style.height = (swap ? sW : sH) + 'px';
    stage.style.width = sW + 'px';
    stage.style.height = sH + 'px';
    stage.style.transform = `translate(-50%,-50%) rotate(${rot}deg)`;
}

function applyTransform() {
    sizeStage('sourceScroll', 'sourceWrap', 'sourceStage');
    sizeStage('resultScroll', 'resultWrap', 'resultStage');
    document.querySelectorAll('.zoomlabel').forEach(
        el => el.textContent = Math.round(zoom * 100) + '%');
}

function zoomBy(f) { zoom = clampZoom(zoom * f); applyTransform(); }
function zoomReset() { zoom = 1; rotation = 0; applyTransform(); }
function rotateBy(d) { rotation = (rotation + d) % 360; applyTransform(); }

function escapeHtml(v) {
    return String(v).replace(/[&<>"']/g, c => ({
        '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
    })[c]);
}

function dist(a, b) {
    return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

function polygonPoints(poly) {
    return poly.map(p => `${p[0]},${p[1]}`).join(' ');
}

function setActive(id) {
    document.querySelectorAll('[data-id]').forEach(el => {
        el.classList.toggle('active', Number(el.dataset.id) === id);
    });
    if (id === null) return;
    const item = pages[currentPage].items.find(x => x.id === id);
    if (!item) return;
    document.getElementById('details').innerHTML =
        `<strong>${escapeHtml(item.text)}</strong>` +
        `<small>Vùng #${item.id + 1} · Độ tin cậy: ${(item.score * 100).toFixed(2)}%</small>`;
}

function makePolygon(item, className) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
    el.setAttribute('points', polygonPoints(item.polygon));
    el.setAttribute('class', className);
    el.dataset.id = item.id;
    el.addEventListener('mouseenter', () => setActive(item.id));
    el.addEventListener('mouseleave', () => setActive(null));
    el.addEventListener('click', () => setActive(item.id));
    return el;
}

// Đặt text OCR đúng vị trí & kích thước của polygon
function makeText(item) {
    const p = item.polygon;
    if (!p || p.length < 4) return null;
    const tl = p[0], tr = p[1], br = p[2], bl = p[3];
    const width = (dist(tl, tr) + dist(bl, br)) / 2;
    const height = (dist(tl, bl) + dist(tr, br)) / 2;
    const el = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    el.setAttribute('x', tl[0]);
    el.setAttribute('y', tl[1] + height * 0.78);
    el.setAttribute('class', 'ocr-text');
    el.setAttribute('font-size', Math.max(height * 0.82, 6));
    if (width > 2) {
        el.setAttribute('textLength', width);
        el.setAttribute('lengthAdjust', 'spacingAndGlyphs');
    }
    el.textContent = item.text;
    return el;
}

function renderPage() {
    const page = pages[currentPage];

    document.getElementById('fileName').textContent = FILE.file;
    document.getElementById('sizeBadge').textContent = FILE.size_kb.toFixed(2) + ' KB';
    document.getElementById('pagesBadge').textContent = pages.length + ' trang';
    document.getElementById('modelBadge').textContent = '🧠 ' + (FILE.det_model || '—');
    document.getElementById('modelName').textContent =
        'Model: ' + (FILE.det_model || '—') + ' + ' + (FILE.rec_model || '—') +
        (FILE.orient ? ' · đã chỉnh hướng' : '');
    document.getElementById('totalTimeBadge').textContent = '⏱ Tổng OCR: ' + FILE.total_time_label;
    document.getElementById('pageInfo').textContent = `${currentPage + 1} / ${pages.length}`;
    document.getElementById('prevBtn').disabled = currentPage === 0;
    document.getElementById('nextBtn').disabled = currentPage === pages.length - 1;
    document.getElementById('srcTime').textContent =
        `Trang ${page.page} · render ${page.render_time_label} · OCR ${page.ocr_time_label}`;

    document.getElementById('sourceImage').src = page.image;
    document.getElementById('resultImage').src = page.image;

    const vb = `0 0 ${page.width} ${page.height}`;
    const sSvg = document.getElementById('sourceSvg');
    const rSvg = document.getElementById('resultSvg');
    sSvg.setAttribute('viewBox', vb);
    rSvg.setAttribute('viewBox', vb);
    sSvg.replaceChildren();
    rSvg.replaceChildren();

    page.items.forEach(item => {
        sSvg.appendChild(makePolygon(item, 'hit'));
        const t = makeText(item);
        if (t) rSvg.appendChild(t);
        rSvg.appendChild(makePolygon(item, 'region'));
    });

    document.getElementById('jsonPre').textContent = JSON.stringify(
        { page: page.page, render_time: page.render_time, ocr_time: page.ocr_time,
          regions: page.items.length, items: page.items }, null, 2);

    document.getElementById('details').textContent = 'Di chuột vào vùng text để xem kết quả OCR.';

    zoom = 1; rotation = 0;           // mỗi trang mới trả về vừa khung, hết xoay
    applyTransform();
    document.querySelectorAll('.scroll-area').forEach(el => el.scrollTop = 0);
}

function setView(v) {
    view = v;
    document.getElementById('btnText').classList.toggle('active', v === 'text');
    document.getElementById('btnJson').classList.toggle('active', v === 'json');
    document.getElementById('resultScroll').style.display = v === 'text' ? '' : 'none';
    document.getElementById('details').style.display = v === 'text' ? '' : 'none';
    document.getElementById('jsonView').style.display = v === 'json' ? 'flex' : 'none';
    if (v === 'text') applyTransform();   // panel vừa hiện lại -> tính lại kích thước
}

function changePage(d) {
    const n = currentPage + d;
    if (n < 0 || n >= pages.length) return;
    currentPage = n;
    renderPage();
}

// Giữ Ctrl/Cmd + lăn chuột để zoom
['sourceScroll', 'resultScroll'].forEach(id => {
    document.getElementById(id).addEventListener('wheel', e => {
        if (e.ctrlKey || e.metaKey) {
            e.preventDefault();
            zoomBy(e.deltaY < 0 ? 1.1 : 1 / 1.1);
        }
    }, { passive: false });
});
window.addEventListener('resize', () => { if (view === 'text') applyTransform(); });

if (pages.length > 0) renderPage();
else document.getElementById('details').textContent = 'Không có trang nào.';
</script>
</body>
</html>
"""


def build_viewer_html(meta):
    """meta: dict file-level đã có label thời gian. Trả về chuỗi HTML."""
    data = json.dumps(meta, ensure_ascii=False).replace("</", "<\\/")
    htmlout = VIEWER_TEMPLATE.replace("__TITLE__", html.escape(meta["file"]))
    htmlout = htmlout.replace("__FILE_DATA__", data)
    return htmlout


# -------------------------------
# HTML trang tổng
# -------------------------------

def build_master_html(entries):
    rows = []
    for e in entries:
        rows.append(
            "<tr>"
            f'<td><a href="{html.escape(e["stem"])}/index.html">{html.escape(e["file"])}</a></td>'
            f'<td class="model">{html.escape(e.get("det_model", "—"))}'
            f'{" · orient" if e.get("orient") else ""}</td>'
            f'<td class="num">{e["num_pages"]}</td>'
            f'<td class="num">{e["size_kb"]:.2f} KB</td>'
            f'<td class="num">{e["regions"]}</td>'
            f'<td class="num time">{e["total_time_label"]}</td>'
            f'<td class="num">{e["avg_page_label"]}</td>'
            "</tr>"
        )
    body = "\n".join(rows) if rows else '<tr><td colspan="7" class="empty">Chưa có kết quả.</td></tr>'

    total_files = len(entries)
    total_pages = sum(e["num_pages"] for e in entries)
    total_time = sum(e["total_time"] for e in entries)

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PP-OCRv5 · Batch Results</title>
<style>
* {{ box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    background: #eef1f6; margin: 0; padding: 40px 20px; color: #242938; }}
.container {{ max-width: 920px; margin: auto; background: #fff; padding: 28px 32px;
    border-radius: 14px; box-shadow: 0 2px 14px #0001; }}
h2 {{ margin: 0 0 4px; }}
.sub {{ color: #777; font-size: 14px; margin-bottom: 18px; }}
.stats {{ display: flex; gap: 12px; margin-bottom: 22px; flex-wrap: wrap; }}
.stat {{ background: #f3f6ff; border-radius: 10px; padding: 12px 18px; }}
.stat b {{ display: block; font-size: 22px; color: #315bd6; }}
.stat span {{ font-size: 12px; color: #666; }}
table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
th, td {{ padding: 11px 10px; border-bottom: 1px solid #eef0f4; text-align: left; }}
th {{ font-size: 12px; text-transform: uppercase; letter-spacing: .03em; color: #8a90a0; }}
td.num, th.num {{ text-align: right; white-space: nowrap; }}
td.time {{ color: #1b8a4b; font-weight: 600; }}
td.model {{ color: #7c3aed; font-size: 12px; white-space: nowrap; }}
a {{ color: #315bd6; text-decoration: none; font-weight: 600; }}
a:hover {{ text-decoration: underline; }}
.empty {{ text-align: center; color: #999; padding: 24px; }}
</style>
</head>
<body>
<div class="container">
    <h2>PP-OCR — Kết quả xử lý</h2>
    <div class="sub">Chọn một file để so sánh PDF gốc và kết quả OCR.</div>
    <div class="stats">
        <div class="stat"><b>{total_files}</b><span>File</span></div>
        <div class="stat"><b>{total_pages}</b><span>Trang</span></div>
        <div class="stat"><b>{fmt_secs(total_time)}</b><span>Tổng thời gian OCR</span></div>
    </div>
    <table>
        <thead><tr>
            <th>File</th><th>Model</th><th class="num">Trang</th><th class="num">Dung lượng</th>
            <th class="num">Vùng text</th><th class="num">Thời gian OCR</th><th class="num">TB / trang</th>
        </tr></thead>
        <tbody>
{body}
        </tbody>
    </table>
</div>
</body>
</html>
"""


# -------------------------------
# Main (chạy OCR thật)
# -------------------------------

def main():
    import fitz  # PyMuPDF
    from paddleocr import PaddleOCR

    args = sys.argv[1:]
    if args:
        pdf_files = args
    else:
        pdf_files = sorted(glob.glob("*.pdf"))

    if not pdf_files:
        print("Không tìm thấy file PDF nào.")
        sys.exit(1)

    missing = [f for f in pdf_files if not Path(f).exists()]
    if missing:
        print("Không tồn tại:", ", ".join(missing))
        pdf_files = [f for f in pdf_files if f not in missing]
    if not pdf_files:
        sys.exit(1)

    root_dir = Path("viewer_output")
    root_dir.mkdir(parents=True, exist_ok=True)

    print(f"Khởi tạo PaddleOCR (det={DET_MODEL}, rec={REC_MODEL}, "
          f"orient={USE_DOC_ORIENT}, unwarp={USE_UNWARP}, textline={USE_TEXTLINE})...")
    ocr = PaddleOCR(
        device="cpu",
        text_detection_model_name=DET_MODEL,
        text_recognition_model_name=REC_MODEL,
        use_doc_orientation_classify=USE_DOC_ORIENT,
        use_doc_unwarping=USE_UNWARP,
        use_textline_orientation=USE_TEXTLINE,
    )

    for pdf_file in pdf_files:
        pdf_path = Path(pdf_file)
        stem = pdf_path.stem
        out_dir = root_dir / stem
        pages_dir = out_dir / "pages"
        out_dir.mkdir(parents=True, exist_ok=True)
        pages_dir.mkdir(parents=True, exist_ok=True)

        size_kb = pdf_path.stat().st_size / 1024.0
        print(f"\n===== {pdf_file} ({size_kb:.2f} KB) =====")

        doc = fitz.open(pdf_file)
        pages = []
        file_ocr_time = 0.0

        for page_index, page in enumerate(doc):
            page_number = page_index + 1
            print(f"  Trang {page_number}/{len(doc)}...", end="", flush=True)

            t0 = time.perf_counter()
            pix = page.get_pixmap(matrix=fitz.Matrix(RENDER_SCALE, RENDER_SCALE), alpha=False)
            image_name = f"page_{page_number:03d}.png"
            pix.save(str(pages_dir / image_name))
            render_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            results = ocr.predict(str(pages_dir / image_name))
            ocr_time = time.perf_counter() - t1
            file_ocr_time += ocr_time

            items = extract_result(results[0]) if results else []

            pages.append({
                "page": page_number,
                "image": f"pages/{image_name}",
                "width": pix.width,
                "height": pix.height,
                "render_time": round(render_time, 3),
                "render_time_label": fmt_secs(render_time),
                "ocr_time": round(ocr_time, 3),
                "ocr_time_label": fmt_secs(ocr_time),
                "items": items,
            })
            print(f" {len(items)} vùng · {fmt_secs(ocr_time)}")

        doc.close()

        regions = sum(len(p["items"]) for p in pages)
        num_pages = len(pages)
        meta = {
            "file": pdf_file,
            "stem": stem,
            "size_kb": round(size_kb, 2),
            "num_pages": num_pages,
            "regions": regions,
            "det_model": DET_MODEL,
            "rec_model": REC_MODEL,
            "orient": bool(USE_DOC_ORIENT or USE_UNWARP or USE_TEXTLINE),
            "total_time": round(file_ocr_time, 3),
            "total_time_label": fmt_secs(file_ocr_time),
            "avg_page_label": fmt_secs(file_ocr_time / num_pages) if num_pages else "—",
            "pages": pages,
        }

        with open(out_dir / "result.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in meta.items() if k != "pages"},
                      f, ensure_ascii=False, indent=2)
        with open(out_dir / "index.html", "w", encoding="utf-8") as f:
            f.write(build_viewer_html(meta))

        print(f"  -> {num_pages} trang · {regions} vùng · tổng {fmt_secs(file_ocr_time)}")

    # Trang tổng: quét tất cả meta.json (gộp cả lần chạy trước)
    entries = []
    for meta_path in sorted(root_dir.glob("*/meta.json")):
        try:
            with open(meta_path, encoding="utf-8") as f:
                entries.append(json.load(f))
        except Exception:
            pass
    entries.sort(key=lambda e: e["file"])
    (root_dir / "index.html").write_text(build_master_html(entries), encoding="utf-8")

    print("\n===================================")
    print("HOÀN TẤT")
    print(f"Số file: {len(entries)}")
    print(f"Mở: {(root_dir / 'index.html').resolve()}")
    print("===================================")


if __name__ == "__main__":
    main()