"""
안과 전공 서적(PDF)에서 Figure 이미지, Figure Number, 캡션을 추출하는 파이프라인.

사용 모델: PubLayNet / Faster R-CNN R-50-FPN 3x (via layoutparser + Detectron2)
"""

import csv
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pdf2image import convert_from_path, pdfinfo_from_path
from PIL import Image, ImageDraw, ImageFont

import torch
import layoutparser as lp

# ── PyTorch 2.6+ 호환성 ────────────────────────────────────────────
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# ── 상수 ───────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_CONFIG = str(
    _PROJECT_ROOT / "models" / "PubLayNet" / "faster_rcnn_R_50_FPN_3x" / "config.yml"
)
MODEL_WEIGHTS = str(
    _PROJECT_ROOT / "models" / "PubLayNet" / "faster_rcnn_R_50_FPN_3x" / "model_final.pth"
)

PUBLAYNET_LABEL_MAP = {
    0: "Text",
    1: "Title",
    2: "List",
    3: "Table",
    4: "Figure",
}

SCORE_THRESHOLD = 0.5
CAPTION_Y_MAX_GAP = 200      # Figure 하단과 Caption 상단 사이 최대 허용 Y 거리 (px)
CAPTION_X_OVERLAP_MIN = 0.3   # Figure-Caption X축 최소 겹침 비율

FIGURE_NUM_PATTERN = re.compile(
    r"(Fig(?:ure|\.)\s*\d+[\.\-]?\d*)", re.IGNORECASE
)

OUTPUT_DIR = _PROJECT_ROOT / "output"
IMAGES_DIR = OUTPUT_DIR / "images"
RESULTS_CSV = OUTPUT_DIR / "results.csv"

LABEL_HEIGHT = 40  # 라벨 여백 높이 (px)
CROP_PADDING = 15  # 통합 크롭 영역 주변 여백 (px)


# ═══════════════════════════════════════════════════════════════════
# 1. PDF → 이미지 변환
# ═══════════════════════════════════════════════════════════════════

def get_pdf_page_count(pdf_path: str) -> int:
    """PDF의 총 페이지 수를 반환한다."""
    info = pdfinfo_from_path(pdf_path)
    return info["Pages"]


def pdf_page_iterator(pdf_path: str, dpi: int = 300) -> Iterator[Image.Image]:
    """PDF를 한 페이지씩 변환하여 yield한다 (메모리 절약)."""
    total = get_pdf_page_count(pdf_path)
    for page_num in range(1, total + 1):
        images = convert_from_path(pdf_path, dpi=dpi, first_page=page_num, last_page=page_num)
        yield images[0]


# ═══════════════════════════════════════════════════════════════════
# 2. 레이아웃 분석
# ═══════════════════════════════════════════════════════════════════

def load_layout_model() -> lp.Detectron2LayoutModel:
    """PubLayNet 기반 Detectron2 Layout 모델을 로드한다."""
    return lp.Detectron2LayoutModel(
        config_path=MODEL_CONFIG,
        model_path=MODEL_WEIGHTS,
        extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", SCORE_THRESHOLD],
        label_map=PUBLAYNET_LABEL_MAP,
    )


def detect_layout(model: lp.Detectron2LayoutModel, image: Image.Image) -> lp.Layout:
    """이미지에서 레이아웃 블록을 감지한다."""
    return model.detect(np.array(image))


# ═══════════════════════════════════════════════════════════════════
# 3. Figure ↔ Caption 매칭
# ═══════════════════════════════════════════════════════════════════

def _x_overlap_ratio(a, b) -> float:
    """두 블록의 X축 겹침 비율(작은 쪽 기준)을 계산한다."""
    overlap = max(0, min(a.block.x_2, b.block.x_2) - max(a.block.x_1, b.block.x_1))
    min_width = min(a.block.x_2 - a.block.x_1, b.block.x_2 - b.block.x_1)
    if min_width <= 0:
        return 0.0
    return overlap / min_width


def match_figures_to_captions(
    layout: lp.Layout,
) -> list[tuple]:
    """
    Figure 블록과 가장 가까운 하단 Text 블록을 매칭한다.

    Returns:
        [(figure_block, caption_block | None), ...]
    """
    figures = [b for b in layout if b.type == "Figure"]
    texts = [b for b in layout if b.type == "Text"]

    pairs: list[tuple] = []
    used_texts: set[int] = set()

    for fig in figures:
        best_text = None
        best_dist = float("inf")

        for idx, txt in enumerate(texts):
            if idx in used_texts:
                continue

            if _x_overlap_ratio(fig, txt) < CAPTION_X_OVERLAP_MIN:
                continue

            y_gap = txt.block.y_1 - fig.block.y_2
            if y_gap < -30 or y_gap > CAPTION_Y_MAX_GAP:
                continue

            x_center_fig = (fig.block.x_1 + fig.block.x_2) / 2
            x_center_txt = (txt.block.x_1 + txt.block.x_2) / 2
            dist = abs(y_gap) + abs(x_center_fig - x_center_txt) * 0.3

            if dist < best_dist:
                best_dist = dist
                best_text = (idx, txt)

        if best_text is not None:
            used_texts.add(best_text[0])
            pairs.append((fig, best_text[1]))
        else:
            pairs.append((fig, None))

    return pairs


# ═══════════════════════════════════════════════════════════════════
# 4. OCR & 텍스트 파싱
# ═══════════════════════════════════════════════════════════════════

def ocr_region(image: Image.Image, block) -> str:
    """블록 영역을 크롭한 뒤 pytesseract로 텍스트를 추출한다."""
    x1 = max(0, int(block.block.x_1))
    y1 = max(0, int(block.block.y_1))
    x2 = min(image.width, int(block.block.x_2))
    y2 = min(image.height, int(block.block.y_2))
    cropped = image.crop((x1, y1, x2, y2))
    text = pytesseract.image_to_string(cropped, lang="eng")
    return text.strip()


def parse_figure_number(caption_text: str) -> tuple[str, str]:
    """
    캡션 텍스트에서 Figure Number와 캡션 원본을 분리한다.

    Returns:
        (figure_number, full_caption)
    """
    match = FIGURE_NUM_PATTERN.search(caption_text)
    if match:
        return match.group(1).strip(), caption_text
    return "Unknown", caption_text


# ═══════════════════════════════════════════════════════════════════
# 5. 이미지 크롭 + 라벨 오버레이 + 저장
# ═══════════════════════════════════════════════════════════════════

def _get_font(size: int = 20) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """사용 가능한 폰트를 반환한다."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def crop_and_label_figure(
    page_image: Image.Image,
    figure_block,
    caption_block,
    page_num: int,
    figure_number: str,
) -> Image.Image:
    """Figure+Caption 통합 영역을 크롭하고 상단에 라벨을 그려넣은 이미지를 반환한다."""
    fx1, fy1 = figure_block.block.x_1, figure_block.block.y_1
    fx2, fy2 = figure_block.block.x_2, figure_block.block.y_2

    if caption_block is not None:
        cx1, cy1 = caption_block.block.x_1, caption_block.block.y_1
        cx2, cy2 = caption_block.block.x_2, caption_block.block.y_2
        ux1 = min(fx1, cx1)
        uy1 = min(fy1, cy1)
        ux2 = max(fx2, cx2)
        uy2 = max(fy2, cy2)
    else:
        ux1, uy1, ux2, uy2 = fx1, fy1, fx2, fy2

    x1 = max(0, int(ux1) - CROP_PADDING)
    y1 = max(0, int(uy1) - CROP_PADDING)
    x2 = min(page_image.width, int(ux2) + CROP_PADDING)
    y2 = min(page_image.height, int(uy2) + CROP_PADDING)
    cropped = page_image.crop((x1, y1, x2, y2))

    w, h = cropped.size
    labeled = Image.new("RGB", (w, h + LABEL_HEIGHT), color=(255, 255, 255))
    labeled.paste(cropped, (0, LABEL_HEIGHT))

    draw = ImageDraw.Draw(labeled)
    font = _get_font(size=22)
    label_text = f"[Page: {page_num}, {figure_number}]"
    draw.text((8, 8), label_text, fill=(0, 0, 0), font=font)

    return labeled


def sanitize_filename(name: str) -> str:
    """파일명에 사용할 수 없는 문자를 제거한다."""
    return re.sub(r"[^\w\-.]", "_", name)


def save_figure_image(
    labeled_image: Image.Image,
    page_num: int,
    figure_number: str,
) -> str:
    """라벨이 달린 Figure 이미지를 저장하고 파일명을 반환한다."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    safe_fig = sanitize_filename(figure_number)
    filename = f"p{page_num:03d}_{safe_fig}.jpg"
    filepath = IMAGES_DIR / filename
    labeled_image.save(str(filepath), "JPEG", quality=95)
    return filename


# ═══════════════════════════════════════════════════════════════════
# 6. CSV 저장
# ═══════════════════════════════════════════════════════════════════

def save_results_csv(
    rows: list[dict],
) -> None:
    """추출 결과를 CSV로 저장한다."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filename", "page", "figure_number", "caption"]
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ═══════════════════════════════════════════════════════════════════
# 메인 파이프라인
# ═══════════════════════════════════════════════════════════════════

def process_page(
    model: lp.Detectron2LayoutModel,
    page_image: Image.Image,
    page_num: int,
) -> list[dict]:
    """한 페이지를 처리하여 Figure 메타데이터 목록을 반환한다."""
    layout = detect_layout(model, page_image)
    pairs = match_figures_to_captions(layout)

    results: list[dict] = []
    for fig_block, cap_block in pairs:
        if cap_block is not None:
            caption_text = ocr_region(page_image, cap_block)
            figure_number, caption_raw = parse_figure_number(caption_text)
        else:
            figure_number, caption_raw = "Unknown", ""

        labeled_img = crop_and_label_figure(
            page_image, fig_block, cap_block, page_num, figure_number
        )
        filename = save_figure_image(labeled_img, page_num, figure_number)

        results.append({
            "filename": filename,
            "page": page_num,
            "figure_number": figure_number,
            "caption": caption_raw,
        })

    return results


def main(pdf_path: str) -> None:
    path = Path(pdf_path)
    if not path.exists():
        print(f"[ERROR] 파일을 찾을 수 없습니다: {path}")
        sys.exit(1)

    total_pages = get_pdf_page_count(str(path))
    print(f"PDF: {path.name} ({total_pages}페이지)")

    print("Layout 모델 로드 중...")
    model = load_layout_model()

    all_results: list[dict] = []

    for i, page_image in enumerate(pdf_page_iterator(str(path)), start=1):
        print(f"  [{i}/{total_pages}] 페이지 처리 중...", end="", flush=True)
        page_results = process_page(model, page_image, page_num=i)
        all_results.extend(page_results)
        fig_count = len(page_results)
        print(f" → Figure {fig_count}개 추출")

    save_results_csv(all_results)
    print(f"\n결과 저장: {RESULTS_CSV}")
    print(f"이미지 저장: {IMAGES_DIR}/")
    print(f"\n총 추출된 Figure 개수: {len(all_results)}개")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("사용법: python main.py <PDF 파일 경로>")
        sys.exit(1)
    main(sys.argv[1])
