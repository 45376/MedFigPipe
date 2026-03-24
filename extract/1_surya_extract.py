import os
import glob
import re
import gc
import torch
import numpy as np
from PIL import Image
from pdf2image import convert_from_path, pdfinfo_from_path
import cv2

try:
    import fitz  # PyMuPDF
    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False
    print("[경고] PyMuPDF(fitz)를 찾을 수 없습니다. pip install pymupdf")

try:
    from surya.settings import settings
    from surya.foundation import FoundationPredictor
    from surya.layout import LayoutPredictor
    from surya.detection import DetectionPredictor
    from surya.recognition import RecognitionPredictor
    from surya.common.surya.schema import TaskNames
except ImportError as e:
    print(f"surya-ocr 임포트 중 오류 발생: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# ── 기본 설정 ──────────────────────────────────────────────
INPUT_DIR  = "input"
OUTPUT_DIR = "output"
DEBUG_DIR  = "debug_output"
DEBUG_MODE = True
DPI        = 300

PICTURE_LABELS = ["Picture", "Image", "Figure"]
CAPTION_LABELS = ["Caption", "Text"]

MIN_IMAGE_WIDTH  = 150
MIN_IMAGE_HEIGHT = 150
MAX_ASPECT_RATIO = 10.0

# 캡션 최대 탐색 거리 (Picture와 캡션 사이)
CAPTION_MAX_DISTANCE = 300

# FIGURE 판별 패턴 (중간에 등장해도 되도록 search 사용)
FIG_NUM_PATTERN = re.compile(
    r"(?:Figure|Fig\.?)\s*([a-zA-Z0-9]+(?:[.\-][a-zA-Z0-9]+)*)",
    re.IGNORECASE,
)

_NORMALIZE_RE = re.compile(r"[\xad\u200b]")
_SPACE_NORMALIZE_RE = re.compile(r"[\xa0\u2002\u2003\u2009\u202f]+")

def normalize_text(text: str) -> str:
    text = _NORMALIZE_RE.sub("", text)
    text = _SPACE_NORMALIZE_RE.sub(" ", text)
    return text.strip()

def is_valid_size(w: int, h: int) -> bool:
    if w < MIN_IMAGE_WIDTH or h < MIN_IMAGE_HEIGHT:
        return False
    if max(w, h) / max(min(w, h), 1) > MAX_ASPECT_RATIO:
        return False
    return True

def bbox_distance(bbox1, bbox2):
    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2

    if x2_max < x1_min: dx = x1_min - x2_max
    elif x2_min > x1_max: dx = x2_min - x1_max
    else: dx = 0

    if y2_max < y1_min: dy = y1_min - y2_max
    elif y2_min > y1_max: dy = y2_min - y1_max
    else: dy = 0

    return (dx**2 + dy**2) ** 0.5

def _fitz_text_in_region(fitz_page, bbox, scale):
    bx1, by1, bx2, by2 = bbox
    inv_scale = 1.0 / scale
    rect = fitz.Rect(bx1 * inv_scale, by1 * inv_scale, bx2 * inv_scale, by2 * inv_scale)
    # 주변 텍스트 포함 범위 확대 (약 10pt)
    rect.x0 -= 10
    rect.y0 -= 10
    rect.x1 += 10
    rect.y1 += 10

    texts = []
    try:
        for block in fitz_page.get_text("blocks"):
            if block[6] != 0: continue
            brect = fitz.Rect(block[0], block[1], block[2], block[3])
            # Surya bbox 영역과 많이 겹치거나 포함되는 텍스트를 추출
            if rect.intersects(brect):
                texts.append(normalize_text(block[4].strip()))
    except Exception:
        pass
    return " ".join(texts)

def get_valid_captions(layout_pred, page_img, fitz_page_obj, scale, ocr_tools):
    """
    Surya Layout의 Caption (또는 Text) 영역 중,
    'FIGURE x.x' 가 포함된 블록만 필터링하여 반환합니다.
    """
    valid_captions = []
    rec_pred, det_pred = ocr_tools

    for item in layout_pred.bboxes:
        if item.label not in CAPTION_LABELS:
            continue
        cx1, cy1, cx2, cy2 = map(int, item.bbox)
        bbox = (cx1, cy1, cx2, cy2)

        text = ""
        # 1. fitz로 텍스트 확인
        if fitz_page_obj is not None:
            text = _fitz_text_in_region(fitz_page_obj, bbox, scale)

        # 2. 텍스트가 없으면 OCR로 확인
        if not text.strip() and ocr_tools[0] is not None:
            crop = page_img.crop(bbox)
            try:
                ocr_res = rec_pred([crop], task_names=[TaskNames.ocr_with_boxes], det_predictor=det_pred)
                if ocr_res and ocr_res[0].text_lines:
                    text = normalize_text(" ".join(l.text for l in ocr_res[0].text_lines))
            except Exception as e:
                pass

        # 3. FIGURE 번호 패턴이 있는지 확인
        m = FIG_NUM_PATTERN.search(text)
        if m:
            valid_captions.append({
                'bbox': bbox,
                'text': text,
                'fig_num': m.group(1)
            })

    return valid_captions

def init_directories():
    for d in [INPUT_DIR, OUTPUT_DIR, DEBUG_DIR]:
        os.makedirs(d, exist_ok=True)
    print(f"디렉토리 준비 완료")

def process_pdfs():
    print("Surya 모델 로드 중...")
    try:
        layout_predictor = LayoutPredictor(FoundationPredictor(checkpoint=settings.LAYOUT_MODEL_CHECKPOINT))
        det_predictor = DetectionPredictor()
        rec_predictor = RecognitionPredictor(FoundationPredictor(checkpoint=settings.RECOGNITION_MODEL_CHECKPOINT))
        ocr_tools = (rec_predictor, det_predictor)
    except Exception as e:
        print(f"Surya 모델 로딩 오류: {e}")
        return

    pdf_files = glob.glob(os.path.join(INPUT_DIR, "*.pdf"))
    if not pdf_files:
        print(f"'{INPUT_DIR}' 폴더에 처리할 PDF가 없습니다.")
        return

    for pdf_path in pdf_files:
        filename = os.path.splitext(os.path.basename(pdf_path))[0]
        pdf_out_dir = os.path.join(OUTPUT_DIR, filename)
        pdf_debug_dir = os.path.join(DEBUG_DIR, filename)
        os.makedirs(pdf_out_dir, exist_ok=True)
        os.makedirs(pdf_debug_dir, exist_ok=True)

        fitz_doc = None
        if FITZ_AVAILABLE:
            try: fitz_doc = fitz.open(pdf_path)
            except Exception: pass

        scale = DPI / 72.0
        total_pages = pdfinfo_from_path(pdf_path)["Pages"]

        for page_num in range(1, total_pages + 1):
            print(f"\n[{filename}] ── 페이지 {page_num}/{total_pages} ──")

            # 1. 이미지 변환
            images = convert_from_path(pdf_path, dpi=DPI, first_page=page_num, last_page=page_num)
            if not images: continue
            page_img = images[0]

            # 2. 레이아웃 인식
            layout_pred = layout_predictor([page_img])[0]

            pictures = []
            for item in layout_pred.bboxes:
                if item.label in PICTURE_LABELS:
                    px1, py1, px2, py2 = map(int, item.bbox)
                    if is_valid_size(px2-px1, py2-py1):
                        pictures.append((px1, py1, px2, py2))

            if not pictures:
                print("    Picture 없음 → 스킵")
                continue

            fitz_page_obj = fitz_doc[page_num - 1] if fitz_doc else None

            # 3. Valid Caption (FIGURE 텍스트를 포함하는 블록) 추출
            valid_captions = get_valid_captions(layout_pred, page_img, fitz_page_obj, scale, ocr_tools)

            if not valid_captions:
                print("    주변에 FIGURE 문자열 없음 → 스킵")
                continue

            # 디버그 이미지 생성 준비
            img_cv = None
            if DEBUG_MODE:
                img_cv = cv2.cvtColor(np.array(page_img), cv2.COLOR_RGB2BGR)
                for pic in pictures:
                    cv2.rectangle(img_cv, (pic[0], pic[1]), (pic[2], pic[3]), (0, 200, 0), 2)
                for cap in valid_captions:
                    c = cap['bbox']
                    cv2.rectangle(img_cv, (c[0], c[1]), (c[2], c[3]), (0, 0, 200), 2)
                    cv2.putText(img_cv, f"FIG {cap['fig_num']}", (c[0], c[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)

            # 4. 각 Picture마다 가장 가까운 Caption과 병합하여 크롭
            used_cap_indices = set()
            for pic_bbox in pictures:
                best_dist, best_cap, best_idx = float('inf'), None, -1
                for i, cap in enumerate(valid_captions):
                    if i in used_cap_indices: continue
                    dist = bbox_distance(pic_bbox, cap['bbox'])
                    if dist < best_dist and dist <= CAPTION_MAX_DISTANCE:
                        best_dist = dist
                        best_cap = cap
                        best_idx = i

                if best_cap is None:
                    continue

                used_cap_indices.add(best_idx)

                # 병합: 두 bbox를 감싸는 최소 사각형
                px1, py1, px2, py2 = pic_bbox
                cx1, cy1, cx2, cy2 = best_cap['bbox']

                crop_x1 = max(0, min(px1, cx1))
                crop_y1 = max(0, min(py1, cy1))
                crop_x2 = min(page_img.width, max(px2, cx2))
                crop_y2 = min(page_img.height, max(py2, cy2))

                crop_img = page_img.crop((crop_x1, crop_y1, crop_x2, crop_y2))
                out_name = f"{filename}_page{page_num}_Fig{best_cap['fig_num']}.png"
                out_path = os.path.join(pdf_out_dir, out_name)

                try:
                    crop_img.save(out_path)
                    print(f"    → 저장: {out_name} (dist={best_dist:.0f})")
                    if img_cv is not None:
                        cv2.rectangle(img_cv, (crop_x1, crop_y1), (crop_x2, crop_y2), (255, 0, 0), 4) # 파란색 굵은 박스로 병합 영역 표시
                except Exception as e:
                    print(f"    [오류] 저장 실패: {e}")

            if img_cv is not None:
                cv2.imwrite(os.path.join(pdf_debug_dir, f"debug_{filename}_page{page_num}.png"), img_cv)

            del page_img, images, layout_pred
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if fitz_doc: fitz_doc.close()

if __name__ == "__main__":
    init_directories()
    process_pdfs()
