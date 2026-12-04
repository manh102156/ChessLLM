import os
import ctypes
import math
from typing import TYPE_CHECKING
import cv2
import numpy as np
import chess
from PIL import Image, ImageDraw, ImageFont

from config import UITheme, UIText

if TYPE_CHECKING:
    from game.gui import ChessOpenCVGUI

# Kích hoạt chế độ hiển thị độ phân giải thực (High-DPI) trên Windows
if os.name == "nt":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


# Lớp giao tiếp Win32 API giúp căn giữa cửa sổ OpenCV và cố định con trỏ mũi tên trên Windows
class Win32WindowHelper:
    IDC_ARROW = 32512
    GCLP_HCURSOR = -12

    def __init__(self):
        self.enabled = os.name == "nt"
        if self.enabled:
            self.user32 = ctypes.windll.user32
            self.h_arrow = self.user32.LoadCursorW(None, self.IDC_ARROW)
        else:
            self.user32 = None
            self.h_arrow = None

    def fix_cursor_to_arrow(self, win_name: str):
        if not self.enabled:
            return
        try:
            hwnd = self.user32.FindWindowW(None, win_name)
            if hwnd:
                setter = (
                    self.user32.SetClassLongPtrW
                    if ctypes.sizeof(ctypes.c_void_p) == 8
                    else self.user32.SetClassLongW
                )
                setter(hwnd, self.GCLP_HCURSOR, self.h_arrow)
                child_hwnd = self.user32.GetWindow(hwnd, 5)
                if child_hwnd:
                    setter(child_hwnd, self.GCLP_HCURSOR, self.h_arrow)
            self.user32.SetCursor(self.h_arrow)
        except Exception:
            pass

    def force_arrow_cursor_now(self):
        if not self.enabled:
            return
        try:
            self.user32.SetCursor(self.h_arrow)
        except Exception:
            pass

    def center_window(self, win_name: str, win_w: int, win_h: int):
        if not self.enabled:
            return
        try:
            screen_w = self.user32.GetSystemMetrics(0)
            screen_h = self.user32.GetSystemMetrics(1)
            pos_x = max(0, (screen_w - win_w) // 2)
            pos_y = max(0, (screen_h - win_h) // 2 - 20)
            cv2.moveWindow(win_name, pos_x, pos_y)
        except Exception:
            pass


# Lớp nạp và lưu đệm phông chữ hệ thống (ưu tiên Segoe UI & Consolas trên Windows)
class TrueTypeFontRenderer:
    def __init__(self):
        self.fonts = {}
        self.font_regular = self._find_font(
            ["segoeui.ttf", "arial.ttf"],
            [
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ],
        )
        self.font_semibold = self._find_font(
            ["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"],
            [
                "/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ],
        )
        self.font_bold = self._find_font(
            ["segoeuib.ttf", "seguisb.ttf", "arialbd.ttf"],
            [
                "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ],
        )
        self.font_mono_regular = self._find_font(
            ["consola.ttf", "lucon.ttf"],
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            ],
        )
        self.font_mono_bold = self._find_font(
            ["consolab.ttf", "consola.ttf"],
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            ],
        )

    @staticmethod
    def _find_font(win_names, fallback_paths):
        win_dir = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts")
        for name in win_names:
            path = os.path.join(win_dir, name)
            if os.path.exists(path):
                return path
        for path in fallback_paths:
            if os.path.exists(path):
                return path
        return None

    def get_font(self, size=13, weight="regular", mono=False):
        key = (size, weight, mono)
        if key not in self.fonts:
            if mono:
                path = (
                    self.font_mono_bold
                    if weight in ("semibold", "bold")
                    else self.font_mono_regular
                )
            elif weight == "bold":
                path = self.font_bold
            elif weight == "semibold":
                path = self.font_semibold
            else:
                path = self.font_regular
            try:
                self.fonts[key] = (
                    ImageFont.truetype(path, size) if path else ImageFont.load_default()
                )
            except Exception:
                self.fonts[key] = ImageFont.load_default()
        return self.fonts[key]


# Khởi tạo bộ 12 quân cờ Staunton gốc siêu mẫu 4x với đường viền mảnh và bóng đổ tiếp xúc nhẹ
def build_staunton_master_sprites():
    master_sprites = {}
    base_sq = 85
    S = base_sq * 4
    cx = S // 2
    half_S = base_sq * 2
    h_cx = half_S // 2

    for color in [chess.WHITE, chess.BLACK]:
        is_white = color == chess.WHITE
        fill_col = (
            UITheme.WHITE_PIECE_FILL_BGR if is_white else UITheme.BLACK_PIECE_FILL_BGR
        )
        outline_col = (
            UITheme.WHITE_PIECE_OUTLINE_BGR
            if is_white
            else UITheme.BLACK_PIECE_OUTLINE_BGR
        )
        inner_col = (
            UITheme.WHITE_PIECE_INNER_BGR if is_white else UITheme.BLACK_PIECE_INNER_BGR
        )

        for pt in [
            chess.PAWN,
            chess.ROOK,
            chess.KNIGHT,
            chess.BISHOP,
            chess.QUEEN,
            chess.KING,
        ]:
            img = np.zeros((S, S, 4), dtype=np.uint8)

            def sc(v):
                return int(v * 2)

            def draw_poly(pts_list, fill, border, thick=8):
                pts = np.array(
                    [(sc(px), sc(py)) for px, py in pts_list], dtype=np.int32
                )
                cv2.fillPoly(img, [pts], (*fill, 255), cv2.LINE_AA)
                cv2.polylines(img, [pts], True, (*border, 255), thick, cv2.LINE_AA)

            def draw_circle(center, radius, fill, border, thick=8):
                c_pt = (sc(center[0]), sc(center[1]))
                cv2.circle(img, c_pt, sc(radius), (*fill, 255), -1, cv2.LINE_AA)
                if thick > 0:
                    cv2.circle(
                        img, c_pt, sc(radius), (*border, 255), thick, cv2.LINE_AA
                    )

            # Bóng đổ tiếp xúc nhẹ dưới chân quân cờ
            cv2.ellipse(
                img,
                (cx + 3, S - 46),
                (96, 17),
                0,
                0,
                360,
                (12, 10, 8, 56),
                -1,
                cv2.LINE_AA,
            )
            base_pts = [
                (h_cx - 50, half_S - 26),
                (h_cx + 50, half_S - 26),
                (h_cx + 42, half_S - 40),
                (h_cx - 42, half_S - 40),
            ]

            if pt == chess.PAWN:
                body_pts = [
                    (h_cx - 34, half_S - 40),
                    (h_cx + 34, half_S - 40),
                    (h_cx + 18, half_S - 88),
                    (h_cx - 18, half_S - 88),
                ]
                draw_poly(body_pts, fill_col, outline_col, 8)
                draw_poly(
                    [
                        (h_cx - 26, half_S - 86),
                        (h_cx + 26, half_S - 86),
                        (h_cx + 22, half_S - 96),
                        (h_cx - 22, half_S - 96),
                    ],
                    fill_col,
                    outline_col,
                    6,
                )
                draw_circle((h_cx, half_S - 116), 22, fill_col, outline_col, 8)
            elif pt == chess.ROOK:
                tower_pts = [
                    (h_cx - 36, half_S - 40),
                    (h_cx + 36, half_S - 40),
                    (h_cx + 28, half_S - 105),
                    (h_cx + 40, half_S - 115),
                    (h_cx + 40, half_S - 138),
                    (h_cx + 22, half_S - 138),
                    (h_cx + 22, half_S - 124),
                    (h_cx + 10, half_S - 124),
                    (h_cx + 10, half_S - 138),
                    (h_cx - 10, half_S - 138),
                    (h_cx - 10, half_S - 124),
                    (h_cx - 22, half_S - 124),
                    (h_cx - 22, half_S - 138),
                    (h_cx - 40, half_S - 138),
                    (h_cx - 40, half_S - 115),
                    (h_cx - 28, half_S - 105),
                ]
                draw_poly(tower_pts, fill_col, outline_col, 8)
                cv2.line(
                    img,
                    (sc(h_cx - 24), sc(half_S - 102)),
                    (sc(h_cx + 24), sc(half_S - 102)),
                    (*inner_col, 255),
                    5,
                    cv2.LINE_AA,
                )
            elif pt == chess.KNIGHT:
                horse_pts = [
                    (h_cx - 38, half_S - 40),
                    (h_cx + 38, half_S - 40),
                    (h_cx + 34, half_S - 78),
                    (h_cx + 26, half_S - 112),
                    (h_cx + 10, half_S - 136),
                    (h_cx - 4, half_S - 146),
                    (h_cx - 12, half_S - 132),
                    (h_cx - 38, half_S - 114),
                    (h_cx - 44, half_S - 96),
                    (h_cx - 22, half_S - 90),
                    (h_cx - 8, half_S - 98),
                    (h_cx - 18, half_S - 72),
                ]
                draw_poly(horse_pts, fill_col, outline_col, 8)
                cv2.circle(
                    img,
                    (sc(h_cx - 14), sc(half_S - 116)),
                    7,
                    (*inner_col, 255),
                    -1,
                    cv2.LINE_AA,
                )
            elif pt == chess.BISHOP:
                mitre_pts = [
                    (h_cx - 36, half_S - 40),
                    (h_cx + 36, half_S - 40),
                    (h_cx + 26, half_S - 75),
                    (h_cx + 32, half_S - 104),
                    (h_cx + 16, half_S - 130),
                    (h_cx, half_S - 142),
                    (h_cx - 16, half_S - 130),
                    (h_cx - 32, half_S - 104),
                    (h_cx - 26, half_S - 75),
                ]
                draw_poly(mitre_pts, fill_col, outline_col, 8)
                draw_circle((h_cx, half_S - 148), 7, fill_col, outline_col, 6)
                cv2.line(
                    img,
                    (sc(h_cx), sc(half_S - 116)),
                    (sc(h_cx), sc(half_S - 92)),
                    (*inner_col, 255),
                    6,
                    cv2.LINE_AA,
                )
                cv2.line(
                    img,
                    (sc(h_cx - 11), sc(half_S - 104)),
                    (sc(h_cx + 11), sc(half_S - 104)),
                    (*inner_col, 255),
                    6,
                    cv2.LINE_AA,
                )
            elif pt == chess.QUEEN:
                crown_pts = [
                    (h_cx - 38, half_S - 40),
                    (h_cx + 38, half_S - 40),
                    (h_cx + 46, half_S - 124),
                    (h_cx + 22, half_S - 92),
                    (h_cx + 14, half_S - 132),
                    (h_cx, half_S - 96),
                    (h_cx - 14, half_S - 132),
                    (h_cx - 22, half_S - 92),
                    (h_cx - 46, half_S - 124),
                ]
                draw_poly(crown_pts, fill_col, outline_col, 8)
                for px, py in [
                    (h_cx - 46, half_S - 128),
                    (h_cx - 14, half_S - 136),
                    (h_cx, half_S - 102),
                    (h_cx + 14, half_S - 136),
                    (h_cx + 46, half_S - 128),
                ]:
                    draw_circle((px, py), 6, fill_col, outline_col, 6)
            elif pt == chess.KING:
                cv2.line(
                    img,
                    (sc(h_cx), sc(half_S - 160)),
                    (sc(h_cx), sc(half_S - 130)),
                    (*outline_col, 255),
                    13,
                    cv2.LINE_AA,
                )
                cv2.line(
                    img,
                    (sc(h_cx - 14), sc(half_S - 147)),
                    (sc(h_cx + 14), sc(half_S - 147)),
                    (*outline_col, 255),
                    13,
                    cv2.LINE_AA,
                )
                cv2.line(
                    img,
                    (sc(h_cx), sc(half_S - 158)),
                    (sc(h_cx), sc(half_S - 132)),
                    (*fill_col, 255),
                    5,
                    cv2.LINE_AA,
                )
                cv2.line(
                    img,
                    (sc(h_cx - 12), sc(half_S - 147)),
                    (sc(h_cx + 12), sc(half_S - 147)),
                    (*fill_col, 255),
                    5,
                    cv2.LINE_AA,
                )
                king_pts = [
                    (h_cx - 38, half_S - 40),
                    (h_cx + 38, half_S - 40),
                    (h_cx + 34, half_S - 82),
                    (h_cx + 40, half_S - 116),
                    (h_cx + 18, half_S - 132),
                    (h_cx, half_S - 120),
                    (h_cx - 18, half_S - 132),
                    (h_cx - 40, half_S - 116),
                    (h_cx - 34, half_S - 82),
                ]
                draw_poly(king_pts, fill_col, outline_col, 8)
                cv2.line(
                    img,
                    (sc(h_cx - 26), sc(half_S - 76)),
                    (sc(h_cx + 26), sc(half_S - 76)),
                    (*inner_col, 255),
                    6,
                    cv2.LINE_AA,
                )

            draw_poly(base_pts, fill_col, outline_col, 8)
            cv2.line(
                img,
                (sc(h_cx - 36), sc(half_S - 33)),
                (sc(h_cx + 36), sc(half_S - 33)),
                (*inner_col, 255),
                5,
                cv2.LINE_AA,
            )
            master_sprites[(color, pt)] = img

    return master_sprites


# Thu phóng bộ sprite gốc sang kích thước ô cờ hiện tại giúp thay đổi kích thước cửa sổ mượt mà
def resize_sprites(master_sprites: dict, size_px: int) -> dict:
    return {
        key: cv2.resize(sprite, (size_px, size_px), interpolation=cv2.INTER_AREA)
        for key, sprite in master_sprites.items()
    }


# Hòa trộn hình ảnh quân cờ có kênh trong suốt (Alpha Blending) lên vùng đích
def overlay_sprite(canvas, x, y, sprite, size_px):
    h_img, w_img = canvas.shape[:2]
    if x < 0 or y < 0 or x + size_px > w_img or y + size_px > h_img:
        return
    alpha = sprite[:, :, 3:4].astype(np.float32) / 255.0
    fg = sprite[:, :, :3].astype(np.float32)
    bg = canvas[y : y + size_px, x : x + size_px].astype(np.float32)
    canvas[y : y + size_px, x : x + size_px] = (fg * alpha + bg * (1.0 - alpha)).astype(
        np.uint8
    )


# Pha màu bán trong suốt lên một ô cờ đơn lẻ để tránh chói mắt
def blend_square_tint(canvas, x, y, size_px, color_bgr, alpha):
    roi = canvas[y : y + size_px, x : x + size_px].astype(np.float32)
    tint = np.full_like(roi, color_bgr, dtype=np.float32)
    canvas[y : y + size_px, x : x + size_px] = (
        tint * alpha + roi * (1.0 - alpha)
    ).astype(np.uint8)


# Vẽ mũi tên gợi ý mảnh, ít lấn át quân cờ theo chuẩn phần mềm phân tích chuyên nghiệp
def draw_refined_hint_arrow(
    canvas, pt1, pt2, fill_bgr, border_bgr, alpha=0.76, scale=1.0
):
    x1, y1 = float(pt1[0]), float(pt1[1])
    x2, y2 = float(pt2[0]), float(pt2[1])
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 12:
        return

    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    sx, sy = x1 + ux * 10.0, y1 + uy * 10.0
    ex, ey = x2 - ux * 10.0, y2 - uy * 10.0
    head_len = 24.0 * scale
    head_half_w = 13.5 * scale
    shaft_half_w = 5.2 * scale
    bx, by = ex - ux * head_len, ey - uy * head_len

    poly_pts = np.array(
        [
            [sx + px * shaft_half_w, sy + py * shaft_half_w],
            [bx + px * shaft_half_w, by + py * shaft_half_w],
            [bx + px * head_half_w, by + py * head_half_w],
            [ex, ey],
            [bx - px * head_half_w, by - py * head_half_w],
            [bx - px * shaft_half_w, by - py * shaft_half_w],
            [sx - px * shaft_half_w, sy - py * shaft_half_w],
        ],
        dtype=np.int32,
    )

    overlay = canvas.copy()
    cv2.fillPoly(overlay, [poly_pts], fill_bgr, cv2.LINE_AA)
    cv2.polylines(overlay, [poly_pts], True, border_bgr, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)


# Tính toán độ trong suốt, độ sáng và kích thước mũi tên giảm dần theo mức tự tin (#1 rõ nhất -> #3 dịu nhất)
def _compute_hint_arrow_style(
    rank_idx: int,
    prob: float,
    max_prob: float,
    fill_bgr: tuple,
    border_bgr: tuple,
    sel_idx,
):
    rel = max(0.0, min(1.0, prob / max_prob)) if max_prob > 0 else 0.0
    strength = 0.72 * (rel**0.55) + 0.28 * (1.0, 0.72, 0.44)[min(rank_idx, 2)]

    if sel_idx is not None:
        alpha, scale, lum = (
            (0.94, 1.06, 1.06) if rank_idx == sel_idx else (0.28, 0.86, 0.78)
        )
    else:
        alpha = 0.32 + 0.60 * strength
        scale = 0.86 + 0.16 * strength
        lum = 0.76 + 0.28 * strength

    adj_fill = tuple(min(255, max(0, int(round(c * lum)))) for c in fill_bgr)
    adj_border = tuple(
        min(255, max(0, int(round(c * (0.85 + 0.15 * lum))))) for c in border_bgr
    )
    return adj_fill, adj_border, alpha, scale


# Vẽ chỉ báo nước đi hợp lệ dạng chấm tròn nhỏ và vòng tròn mỏng bán trong suốt
def draw_legal_indicator(canvas, cx, cy, sq_px, is_capture: bool):
    overlay = canvas.copy()
    if is_capture:
        r = max(14, int(sq_px * 0.43))
        cv2.circle(
            overlay,
            (cx, cy),
            r,
            UITheme.LEGAL_INDICATOR_BGR,
            max(3, sq_px // 28),
            cv2.LINE_AA,
        )
        cv2.addWeighted(overlay, 0.36, canvas, 0.64, 0, canvas)
    else:
        r = max(7, int(sq_px * 0.13))
        cv2.circle(overlay, (cx, cy), r, UITheme.LEGAL_INDICATOR_BGR, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.38, canvas, 0.62, 0, canvas)


# Chọn bảng màu cho nút bấm theo vai trò ngữ nghĩa và trạng thái tương tác (normal/hover/pressed/disabled)
def _resolve_button_style(key: str, ctrl, is_enabled: bool, state: str):
    if not is_enabled:
        return (
            UITheme.BTN_DISABLED_BG_RGB,
            UITheme.BTN_DISABLED_BORDER_RGB,
            UITheme.TEXT_MUTED_RGB,
        )

    role_styles = {
        "primary": (
            {
                "normal": UITheme.ACCENT_GOLD_RGB,
                "hover": UITheme.ACCENT_GOLD_HOVER_RGB,
                "pressed": UITheme.ACCENT_GOLD_PRESSED_RGB,
            },
            UITheme.ACCENT_GOLD_BORDER_RGB,
            UITheme.TEXT_DARK_RGB,
        ),
        "toggle_on": (
            {
                "normal": UITheme.ACCENT_OLIVE_RGB,
                "hover": UITheme.ACCENT_OLIVE_HOVER_RGB,
                "pressed": UITheme.ACCENT_OLIVE_PRESSED_RGB,
            },
            UITheme.ACCENT_OLIVE_BORDER_RGB,
            UITheme.TEXT_DARK_RGB,
        ),
        "destructive": (
            {
                "normal": UITheme.DANGER_BG_RGB,
                "hover": UITheme.DANGER_HOVER_RGB,
                "pressed": UITheme.DANGER_PRESSED_RGB,
            },
            UITheme.DANGER_RGB,
            UITheme.TEXT_PRIMARY_RGB,
        ),
        "secondary": (
            {
                "normal": UITheme.PANEL_SEC_RGB,
                "hover": UITheme.ROW_HOVER_RGB,
                "pressed": UITheme.BTN_PRESSED_RGB,
            },
            UITheme.ACCENT_GOLD_RGB if state == "hover" else UITheme.BORDER_RGB,
            UITheme.TEXT_PRIMARY_RGB,
        ),
    }

    if key == "START" and ctrl.state in ("SETUP", "PAUSED", "GAME_OVER"):
        role = "primary"
    elif key == "HINT" and ctrl.hint_enabled:
        role = "toggle_on"
    elif key == "SURRENDER":
        role = "destructive"
    else:
        role = "secondary"

    bg_map, border, txt_col = role_styles[role]
    return bg_map.get(state, bg_map["normal"]), border, txt_col


# Định vị hộp thoại phong quân
def _compute_promotion_popup_geometry(gui: "ChessOpenCVGUI", from_sq: int, to_sq: int):
    scale = gui.BOARD_PX / 800.0
    cell_px = max(40, int(round(64 * scale)))
    gap = max(3, int(round(4 * scale)))
    pad = max(5, int(round(6 * scale)))
    box_w = cell_px * 4 + gap * 3 + pad * 2
    box_h = cell_px + pad * 2

    _, from_y = gui.square_to_screen_xy(from_sq)
    to_x, to_y = gui.square_to_screen_xy(to_sq)
    board_x1, board_x2 = gui.MARGIN_LEFT, gui.MARGIN_LEFT + gui.BOARD_PX
    board_y1, board_y2 = gui.MARGIN_TOP, gui.MARGIN_TOP + gui.BOARD_PX

    bx1 = max(board_x1 + 6, min(to_x + (gui.SQ_PX - box_w) // 2, board_x2 - box_w - 6))

    span_top = min(from_y, to_y)
    span_bottom = max(from_y, to_y) + gui.SQ_PX
    anchor_gap = 8

    if board_y2 - span_bottom >= box_h + anchor_gap:
        by1 = span_bottom + anchor_gap
    elif span_top - board_y1 >= box_h + anchor_gap:
        by1 = span_top - box_h - anchor_gap
    else:
        by1 = max(board_y1 + 6, min(span_bottom, board_y2 - box_h - 6))

    return bx1, by1, box_w, box_h, cell_px, gap, pad


# Tạo danh sách cấu hình (khóa, nhãn hiển thị, trạng thái kích hoạt) cho 6 nút điều khiển
def _get_button_specs(ctrl):
    return [
        ("START", ctrl.start_button_text, True),
        ("SIDE", ctrl.side_button_text, ctrl.is_in_setup),
        ("HINT", ctrl.hint_button_text, ctrl.can_toggle_hint),
        ("UNDO", UIText.BTN_UNDO, ctrl.can_undo),
        ("SURRENDER", UIText.BTN_RESIGN, ctrl.can_surrender),
        ("RESET", UIText.BTN_RESET, ctrl.can_reset),
    ]


# Vẽ bàn cờ, lớp highlight ưu tiên, quân cờ Staunton, mũi tên gợi ý và chỉ báo nước đi hợp lệ trên nền OpenCV
def _render_board_layer(
    canvas, gui: "ChessOpenCVGUI", display_board, is_historical_view
):
    ctrl = gui.ctrl
    last_move = display_board.peek() if display_board.move_stack else None

    for sq in chess.SQUARES:
        x, y = gui.square_to_screen_xy(sq)
        is_light = (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1
        base_col = UITheme.LIGHT_SQ_BGR if is_light else UITheme.DARK_SQ_BGR
        cv2.rectangle(canvas, (x, y), (x + gui.SQ_PX, y + gui.SQ_PX), base_col, -1)

        piece = display_board.piece_at(sq)
        is_king_checked = (
            piece is not None
            and piece.piece_type == chess.KING
            and piece.color == display_board.turn
            and display_board.is_check()
        )
        is_selected = (not is_historical_view) and (ctrl.selected_square == sq)
        is_prev_move = last_move is not None and sq in (
            last_move.from_square,
            last_move.to_square,
        )

        # Áp dụng đúng 1 lớp highlight theo thứ tự ưu tiên: Chiếu > Ô đang chọn > Nước đi trước
        if is_king_checked:
            blend_square_tint(canvas, x, y, gui.SQ_PX, UITheme.DANGER_BGR, 0.42)
            cv2.rectangle(
                canvas,
                (x + 2, y + 2),
                (x + gui.SQ_PX - 2, y + gui.SQ_PX - 2),
                UITheme.DANGER_BGR,
                2,
            )
        elif is_selected:
            blend_square_tint(canvas, x, y, gui.SQ_PX, UITheme.ACCENT_GOLD_BGR, 0.42)
        elif is_prev_move:
            blend_square_tint(canvas, x, y, gui.SQ_PX, UITheme.ACCENT_OLIVE_BGR, 0.34)

    for sq in chess.SQUARES:
        piece = display_board.piece_at(sq)
        if piece is not None:
            x, y = gui.square_to_screen_xy(sq)
            overlay_sprite(
                canvas,
                x,
                y,
                gui.piece_sprites[(piece.color, piece.piece_type)],
                gui.SQ_PX,
            )

    if (not is_historical_view) and ctrl.is_hint_ready_to_display():
        top_hints = ctrl.current_hints[:3]
        max_prob = max((h[2] for h in top_hints), default=1.0)
        sel_idx = gui.selected_hint_idx
        draw_order = [i for i in range(len(top_hints) - 1, -1, -1) if i != sel_idx]
        if sel_idx is not None and 0 <= sel_idx < len(top_hints):
            draw_order.append(sel_idx)

        for rank_idx in draw_order:
            hint_uci, _, hint_prob = top_hints[rank_idx]
            try:
                hint_move = chess.Move.from_uci(hint_uci)
                x1, y1 = gui.square_to_screen_xy(hint_move.from_square)
                x2, y2 = gui.square_to_screen_xy(hint_move.to_square)
                base_fill, base_border = UITheme.ARROW_COLORS_BGR[rank_idx]
                fill_bgr, border_bgr, alpha, scale = _compute_hint_arrow_style(
                    rank_idx, hint_prob, max_prob, base_fill, base_border, sel_idx
                )
                draw_refined_hint_arrow(
                    canvas,
                    (x1 + gui.SQ_PX // 2, y1 + gui.SQ_PX // 2),
                    (x2 + gui.SQ_PX // 2, y2 + gui.SQ_PX // 2),
                    fill_bgr,
                    border_bgr,
                    alpha=alpha,
                    scale=scale,
                )
            except Exception:
                pass

    if not is_historical_view:
        drawn_targets = set()
        for move in ctrl.legal_targets:
            if move.to_square in drawn_targets:
                continue
            drawn_targets.add(move.to_square)
            tx, ty = gui.square_to_screen_xy(move.to_square)
            draw_legal_indicator(
                canvas,
                tx + gui.SQ_PX // 2,
                ty + gui.SQ_PX // 2,
                gui.SQ_PX,
                display_board.is_capture(move),
            )


# Vẽ khu vực Lịch sử nước đi 3 cột kèm thanh cuộn mảnh và vùng tương tác chọn xem lại nước cờ
def _render_history_section(
    draw, gui: "ChessOpenCVGUI", fonts, bounds, is_historical_view
):
    ix1, hist_y1, ix2, hist_y2 = bounds
    ctrl = gui.ctrl

    draw.rounded_rectangle(
        [ix1, hist_y1, ix2, hist_y2],
        radius=5,
        fill=UITheme.PANEL_SEC_RGB,
        outline=UITheme.BORDER_RGB,
        width=1,
    )

    hist_hdr_y = hist_y1 + 10
    draw.text(
        (ix1 + 12, hist_hdr_y),
        UIText.HISTORY_TITLE,
        font=fonts["section"],
        fill=UITheme.TEXT_PRIMARY_RGB,
    )

    total_plies = len(ctrl.san_history)
    if is_historical_view and gui.viewed_ply is not None:
        meta_txt = UIText.VIEWING_PLY_FMT.format(ply=gui.viewed_ply, total=total_plies)
        meta_col = UITheme.ACCENT_GOLD_RGB
    else:
        meta_txt = f"{total_plies} nước"
        meta_col = UITheme.TEXT_SECONDARY_RGB
    draw.text(
        (ix2 - 12, hist_hdr_y + 2),
        meta_txt,
        font=fonts["caption"],
        fill=meta_col,
        anchor="ra",
    )

    col_hdr_y1 = hist_y1 + 38
    col_hdr_y2 = col_hdr_y1 + 30
    draw.line(
        [(ix1 + 1, col_hdr_y1), (ix2 - 1, col_hdr_y1)],
        fill=UITheme.DIVIDER_RGB,
        width=1,
    )
    draw.line(
        [(ix1 + 1, col_hdr_y2), (ix2 - 1, col_hdr_y2)],
        fill=UITheme.DIVIDER_RGB,
        width=1,
    )

    sb_x2 = ix2 - 8
    sb_x1 = sb_x2 - UITheme.SCROLLBAR_W
    table_right = sb_x1 - 8
    col_num_x = ix1 + 14
    col_w_x = ix1 + 64
    col_b_x = col_w_x + (table_right - col_w_x) // 2

    hdr_cy = (col_hdr_y1 + col_hdr_y2) // 2
    for cx, lbl in [
        (col_num_x, UIText.COL_NUM),
        (col_w_x + 8, UIText.COL_WHITE),
        (col_b_x + 8, UIText.COL_BLACK),
    ]:
        draw.text(
            (cx, hdr_cy),
            lbl,
            font=fonts["caption_sb"],
            fill=UITheme.TEXT_SECONDARY_RGB,
            anchor="lm",
        )

    list_top, list_bottom = col_hdr_y2 + 2, hist_y2 - 6
    row_h = UITheme.HISTORY_ROW_H
    max_rows = max(1, (list_bottom - list_top) // row_h)

    history_rows = ctrl.get_history_rows()
    total_rows = len(history_rows)
    max_offset = gui._sync_history_scroll(total_rows, max_rows)

    end_idx = total_rows - gui.history_scroll_offset
    visible_rows = history_rows[max(0, end_idx - max_rows) : end_idx]

    gui.history_move_rects = []
    if not visible_rows:
        draw.text(
            ((ix1 + table_right) // 2, (list_top + list_bottom) // 2),
            UIText.NO_HISTORY_TEXT,
            font=fonts["body"],
            fill=UITheme.TEXT_MUTED_RGB,
            anchor="mm",
        )
    else:
        for vis_i, (stt, w_move, b_move) in enumerate(visible_rows):
            ry1 = list_top + vis_i * row_h
            ry2 = min(list_bottom, ry1 + row_h)
            row_bg = UITheme.PANEL_RGB if vis_i % 2 == 0 else UITheme.ROW_ALT_RGB
            draw.rectangle([ix1 + 2, ry1, table_right, ry2], fill=row_bg)
            draw.line(
                [(ix1 + 10, ry2), (table_right - 4, ry2)],
                fill=UITheme.DIVIDER_RGB,
                width=1,
            )

            ry_mid = (ry1 + ry2) // 2
            draw.text(
                (col_num_x, ry_mid),
                f"{stt}.",
                font=fonts["move_num"],
                fill=UITheme.TEXT_SECONDARY_RGB,
                anchor="lm",
            )

            half_moves = [
                ((stt - 1) * 2 + 1, w_move, col_w_x, col_b_x - 6),
                ((stt - 1) * 2 + 2, b_move, col_b_x, table_right - 4),
            ]
            for ply_num, san_str, cx1, cx2 in half_moves:
                if not san_str:
                    continue
                cell_rect = (cx1, ry1 + 3, cx2, ry2 - 3)
                gui.history_move_rects.append((ply_num, cell_rect))

                is_selected_ply = gui.viewed_ply == ply_num
                if is_selected_ply:
                    draw.rounded_rectangle(
                        list(cell_rect),
                        radius=4,
                        fill=UITheme.ROW_SELECTED_RGB,
                        outline=UITheme.ACCENT_GOLD_RGB,
                        width=1,
                    )
                elif ply_num == total_plies:
                    draw.rounded_rectangle(
                        list(cell_rect), radius=4, fill=UITheme.ROW_CURRENT_RGB
                    )
                elif gui.hovered_history_ply == ply_num:
                    draw.rounded_rectangle(
                        list(cell_rect), radius=4, fill=UITheme.ROW_HOVER_RGB
                    )

                txt_col = (
                    UITheme.ACCENT_GOLD_RGB
                    if is_selected_ply
                    else UITheme.TEXT_PRIMARY_RGB
                )
                draw.text(
                    (cx1 + 8, ry_mid),
                    san_str,
                    font=fonts["notation"],
                    fill=txt_col,
                    anchor="lm",
                )

    # Thanh cuộn mảnh bo tròn
    track_y1, track_y2 = list_top + 4, list_bottom - 4
    track_h = max(16, track_y2 - track_y1)
    draw.rounded_rectangle(
        [sb_x1, track_y1, sb_x2, track_y2], radius=3, fill=UITheme.SCROLL_TRACK_RGB
    )

    if total_rows <= max_rows or max_offset == 0:
        thumb_h, thumb_y1, thumb_col = track_h, track_y1, UITheme.SCROLL_THUMB_IDLE_RGB
    else:
        thumb_h = max(28, int(track_h * (max_rows / float(total_rows))))
        ratio_from_top = 1.0 - (gui.history_scroll_offset / float(max_offset))
        thumb_y1 = track_y1 + int((track_h - thumb_h) * ratio_from_top)
        thumb_col = (
            UITheme.ACCENT_OLIVE_RGB
            if (gui.is_dragging_scrollbar or gui.scrollbar_hovered)
            else UITheme.BORDER_RGB
        )
    draw.rounded_rectangle(
        [sb_x1, thumb_y1, sb_x2, min(track_y2, thumb_y1 + thumb_h)],
        radius=3,
        fill=thumb_col,
    )

    gui.scroll_geometry = {
        "track": (sb_x1 - 4, track_y1, sb_x2 + 4, track_y2),
        "max_offset": max_offset,
        "thumb_h": thumb_h,
    }


# Vẽ khu vực Gợi ý ChessLLM gồm tối đa 3 thẻ nước đi kèm xác suất và thanh tiến trình
def _render_suggestions_section(draw, gui: "ChessOpenCVGUI", fonts, bounds):
    ix1, sugg_y1, ix2, sugg_y2 = bounds
    ctrl = gui.ctrl

    draw.rounded_rectangle(
        [ix1, sugg_y1, ix2, sugg_y2],
        radius=5,
        fill=UITheme.PANEL_SEC_RGB,
        outline=UITheme.BORDER_RGB,
        width=1,
    )
    draw.text(
        (ix1 + 12, sugg_y1 + 9),
        UIText.SUGGESTIONS_TITLE,
        font=fonts["section"],
        fill=UITheme.TEXT_PRIMARY_RGB,
    )
    time_str = UIText.ANALYSIS_TIME_FMT.format(elapsed=ctrl.get_thinking_elapsed())
    draw.text(
        (ix2 - 12, sugg_y1 + 11),
        time_str,
        font=fonts["caption"],
        fill=UITheme.TEXT_SECONDARY_RGB,
        anchor="ra",
    )

    sugg_div_y = sugg_y1 + 38
    draw.line(
        [(ix1 + 1, sugg_div_y), (ix2 - 1, sugg_div_y)],
        fill=UITheme.DIVIDER_RGB,
        width=1,
    )

    if ctrl.is_hint_ready_to_display():
        card_top, card_h, card_gap = sugg_div_y + 8, 46, 5
        for idx, (uci_m, san_m, prob) in enumerate(ctrl.current_hints[:3]):
            cy1 = card_top + idx * (card_h + card_gap)
            cy2 = cy1 + card_h
            cx1, cx2 = ix1 + 8, ix2 - 8
            gui.suggestion_rects.append((idx, (cx1, cy1, cx2, cy2)))

            is_sel = gui.selected_hint_idx == idx
            is_hov = gui.hovered_hint_idx == idx
            rank_col = UITheme.SUGGESTION_COLORS_RGB[idx]
            card_bg = (
                UITheme.ROW_SELECTED_RGB
                if is_sel
                else (UITheme.ROW_HOVER_RGB if is_hov else UITheme.PANEL_RGB)
            )
            draw.rounded_rectangle(
                [cx1, cy1, cx2, cy2],
                radius=4,
                fill=card_bg,
                outline=rank_col if is_sel else UITheme.DIVIDER_RGB,
                width=1,
            )

            text_y = cy1 + 17
            draw.text(
                (cx1 + 10, text_y),
                f"#{idx + 1}",
                font=fonts["move_num"],
                fill=rank_col,
                anchor="lm",
            )
            draw.text(
                (cx1 + 42, text_y),
                san_m,
                font=fonts["notation"],
                fill=UITheme.TEXT_PRIMARY_RGB,
                anchor="lm",
            )
            san_w = draw.textbbox((0, 0), san_m, font=fonts["notation"])[2]
            draw.text(
                (cx1 + 54 + san_w, text_y),
                uci_m,
                font=fonts["move_num"],
                fill=UITheme.TEXT_SECONDARY_RGB,
                anchor="lm",
            )

            pct = max(0.0, min(100.0, prob * 100.0))
            draw.text(
                (cx2 - 10, text_y),
                f"{pct:.1f}%",
                font=fonts["analysis"],
                fill=rank_col,
                anchor="rm",
            )

            bar_x1, bar_x2 = cx1 + 10, cx2 - 10
            bar_y1, bar_y2 = cy2 - 9, cy2 - 5
            draw.rounded_rectangle(
                [bar_x1, bar_y1, bar_x2, bar_y2], radius=2, fill=UITheme.BG_RGB
            )
            fill_w = max(3, int((bar_x2 - bar_x1) * (pct / 100.0)))
            draw.rounded_rectangle(
                [bar_x1, bar_y1, bar_x1 + fill_w, bar_y2], radius=2, fill=rank_col
            )
    else:
        idle_msg = {
            "GAME_OVER": UIText.GAME_OVER_HINT_TEXT,
            "SETUP": UIText.SETUP_HINT_TEXT,
            "PAUSED": UIText.PAUSED_HINT_TEXT,
        }.get(ctrl.state, UIText.WAITING_HINT_TEXT)
        draw.text(
            ((ix1 + ix2) // 2, (sugg_div_y + sugg_y2) // 2),
            idle_msg,
            font=fonts["body"],
            fill=UITheme.TEXT_SECONDARY_RGB,
            anchor="mm",
        )


# Vẽ hộp thoại phong quân neo gần ô đích và popup danh sách phím tắt khi kích hoạt
def _render_popups(
    draw, gui: "ChessOpenCVGUI", fonts, display_board, is_historical_view, show_help
):
    ctrl = gui.ctrl
    gui.promo_rects.clear()
    promo_overlay_sprites = []

    if (not is_historical_view) and (ctrl.pending_promotion is not None):
        from_sq, to_sq = ctrl.pending_promotion
        hint_promos = set()
        if ctrl.is_hint_ready_to_display():
            p_map = {
                "q": chess.QUEEN,
                "r": chess.ROOK,
                "b": chess.BISHOP,
                "n": chess.KNIGHT,
            }
            target_prefix = f"{chess.square_name(from_sq)}{chess.square_name(to_sq)}"
            for h_uci, _, _ in ctrl.current_hints[:3]:
                if len(h_uci) == 5 and h_uci[:4] == target_prefix and h_uci[4] in p_map:
                    hint_promos.add(p_map[h_uci[4]])
            if not hint_promos:
                hint_promos.add(chess.QUEEN)

        pbx1, pby1, pbox_w, pbox_h, cell_px, pgap, ppad = (
            _compute_promotion_popup_geometry(gui, from_sq, to_sq)
        )
        draw.rounded_rectangle(
            [pbx1 + 3, pby1 + 4, pbx1 + pbox_w + 3, pby1 + pbox_h + 4],
            radius=UITheme.PROMO_RADIUS,
            fill=UITheme.SHADOW_RGB,
        )
        draw.rounded_rectangle(
            [pbx1, pby1, pbx1 + pbox_w, pby1 + pbox_h],
            radius=UITheme.PROMO_RADIUS,
            fill=UITheme.PANEL_RGB,
            outline=UITheme.ACCENT_GOLD_RGB,
            width=1,
        )

        promo_sprites = gui.get_promo_sprites(cell_px)
        for idx, pt in enumerate([chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]):
            sx, sy = pbx1 + ppad + idx * (cell_px + pgap), pby1 + ppad
            is_hovered = gui.hovered_promo_pt == pt
            is_hinted = pt in hint_promos

            if is_hovered:
                cell_bg, cell_border = (
                    UITheme.ACCENT_GOLD_RGB,
                    UITheme.ACCENT_GOLD_HOVER_RGB,
                )
            elif is_hinted:
                cell_bg, cell_border = UITheme.ROW_CURRENT_RGB, UITheme.ACCENT_OLIVE_RGB
            else:
                cell_bg, cell_border = UITheme.PANEL_SEC_RGB, UITheme.DIVIDER_RGB

            draw.rounded_rectangle(
                [sx, sy, sx + cell_px, sy + cell_px],
                radius=4,
                fill=cell_bg,
                outline=cell_border,
                width=1,
            )
            if is_hinted and not is_hovered:
                draw.rounded_rectangle(
                    [sx + 16, sy + cell_px - 5, sx + cell_px - 16, sy + cell_px - 2],
                    radius=1,
                    fill=UITheme.SUCCESS_RGB,
                )

            promo_overlay_sprites.append(
                (sx, sy, promo_sprites[(display_board.turn, pt)], cell_px)
            )
            gui.promo_rects[pt] = (sx, sy, sx + cell_px, sy + cell_px)

    if show_help:
        h_cx, h_cy, _ = gui.help_circle
        formatted_lines = [
            f"{k_str:<9}  {desc_str}" for k_str, desc_str in UIText.HOTKEYS_LIST
        ]
        max_w = max(
            draw.textbbox((0, 0), line, font=fonts["move_num"])[2]
            for line in formatted_lines
        )
        title_w = draw.textbbox((0, 0), UIText.HOTKEYS_TITLE, font=fonts["section"])[2]
        pop_w = max(370, max(max_w, title_w) + 32)
        pop_h = 48 + len(formatted_lines) * 24 + 12
        pop_x2, pop_y2 = h_cx - 14, h_cy - 10
        pop_x1, pop_y1 = pop_x2 - pop_w, pop_y2 - pop_h

        draw.rounded_rectangle(
            [pop_x1 + 3, pop_y1 + 4, pop_x2 + 3, pop_y2 + 4],
            radius=6,
            fill=UITheme.SHADOW_RGB,
        )
        draw.rounded_rectangle(
            [pop_x1, pop_y1, pop_x2, pop_y2],
            radius=6,
            fill=UITheme.PANEL_RGB,
            outline=UITheme.BORDER_RGB,
            width=1,
        )
        draw.line(
            [(pop_x1 + 1, pop_y1 + 38), (pop_x2 - 1, pop_y1 + 38)],
            fill=UITheme.DIVIDER_RGB,
            width=1,
        )
        draw.text(
            (pop_x1 + 14, pop_y1 + 9),
            UIText.HOTKEYS_TITLE,
            font=fonts["section"],
            fill=UITheme.ACCENT_GOLD_RGB,
        )
        for i, line in enumerate(formatted_lines):
            draw.text(
                (pop_x1 + 14, pop_y1 + 46 + i * 24),
                line,
                font=fonts["move_num"],
                fill=UITheme.TEXT_PRIMARY_RGB,
            )

    return promo_overlay_sprites


# Kết xuất toàn bộ khung hình ứng dụng cờ vua theo bảng màu olive tối - nâu ấm
def render_gui_frame(gui: "ChessOpenCVGUI"):
    canvas = np.full((gui.WIN_H, gui.WIN_W, 3), UITheme.BG_BGR, dtype=np.uint8)
    ctrl = gui.ctrl
    display_board, is_historical_view = gui.get_display_board()

    # 1. Vẽ bàn cờ, highlight ô cờ, quân cờ Staunton, mũi tên gợi ý và chỉ báo nước đi hợp lệ
    _render_board_layer(canvas, gui, display_board, is_historical_view)

    # 2. Chuyển sang Pillow để kết xuất đường viền bo góc sắc nét, văn bản tiếng Việt và các bảng điều khiển
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    bx_l, by_t = gui.MARGIN_LEFT, gui.MARGIN_TOP
    bx_r, by_b = bx_l + gui.BOARD_PX, by_t + gui.BOARD_PX
    draw.rounded_rectangle(
        [bx_l - 2, by_t - 2, bx_r + 1, by_b + 1],
        radius=UITheme.BOARD_RADIUS,
        outline=UITheme.BOARD_BORDER_RGB,
        width=2,
    )

    fr = gui.font_renderer
    fonts = {
        "title": fr.get_font(UITheme.FONT_TITLE, weight="semibold"),
        "section": fr.get_font(UITheme.FONT_SECTION, weight="semibold"),
        "body": fr.get_font(UITheme.FONT_BODY, weight="regular"),
        "body_sb": fr.get_font(UITheme.FONT_BODY, weight="semibold"),
        "notation": fr.get_font(UITheme.FONT_NOTATION, weight="semibold", mono=True),
        "analysis": fr.get_font(UITheme.FONT_ANALYSIS, weight="regular", mono=True),
        "move_num": fr.get_font(UITheme.FONT_MOVE_NUM, weight="regular", mono=True),
        "coord": fr.get_font(UITheme.FONT_COORD, weight="semibold"),
        "caption": fr.get_font(UITheme.FONT_CAPTION, weight="regular"),
        "caption_sb": fr.get_font(UITheme.FONT_CAPTION, weight="semibold"),
    }

    # Vẽ hệ tọa độ bàn cờ (a-h, 1-8)
    files_str = "abcdefgh" if ctrl.challenger_color == chess.WHITE else "hgfedcba"
    ranks_str = "87654321" if ctrl.challenger_color == chess.WHITE else "12345678"
    for i in range(8):
        draw.text(
            (bx_l + i * gui.SQ_PX + gui.SQ_PX // 2, by_b + 20),
            files_str[i],
            font=fonts["coord"],
            fill=UITheme.COORD_TEXT_RGB,
            anchor="mm",
        )
        draw.text(
            (bx_l - 20, by_t + i * gui.SQ_PX + gui.SQ_PX // 2),
            ranks_str[i],
            font=fonts["coord"],
            fill=UITheme.COORD_TEXT_RGB,
            anchor="mm",
        )

    # 3. Khung bảng điều khiển bên phải
    px1, py1, px2, py2 = (
        gui.PANEL_X,
        gui.PANEL_Y1,
        gui.PANEL_X + gui.PANEL_W,
        gui.PANEL_Y2,
    )
    draw.rounded_rectangle(
        [px1, py1, px2, py2],
        radius=6,
        fill=UITheme.PANEL_RGB,
        outline=UITheme.BORDER_RGB,
        width=1,
    )

    pad = UITheme.PANEL_PADDING
    ix1, ix2 = px1 + pad, px2 - pad
    header_top = py1 + pad

    # 3A. Tiêu đề bảng phải (Header: ChessLLM + trạng thái động cơ + tỉ số Trắng/Đen)
    draw.text(
        (ix1, header_top - 2),
        UIText.APP_TITLE,
        font=fonts["title"],
        fill=UITheme.TEXT_PRIMARY_RGB,
    )

    opp_name = UIText.OPPONENT_NAMES[ctrl.mode_idx]
    status_txt = UIText.STATUS_LABELS.get(ctrl.state, ctrl.state)
    dot_color = {
        "PLAYING": UITheme.SUCCESS_RGB,
        "PAUSED": UITheme.WARNING_RGB,
        "GAME_OVER": UITheme.DANGER_RGB,
    }.get(ctrl.state, UITheme.TEXT_SECONDARY_RGB)

    status_y = header_top + 38
    draw.ellipse([ix1, status_y + 5, ix1 + 8, status_y + 13], fill=dot_color)
    draw.text(
        (ix1 + 14, status_y),
        f"{opp_name} vs ChessLLM  ·  {status_txt}",
        font=fonts["caption"],
        fill=UITheme.TEXT_SECONDARY_RGB,
    )

    opp_score, llm_score = ctrl.scores[ctrl.mode_idx]
    if ctrl.challenger_color == chess.WHITE:
        w_score, b_score, w_side_lbl, b_side_lbl = (
            opp_score,
            llm_score,
            opp_name,
            "ChessLLM",
        )
    else:
        w_score, b_score, w_side_lbl, b_side_lbl = (
            llm_score,
            opp_score,
            "ChessLLM",
            opp_name,
        )

    score_line = f"{UIText.COL_WHITE}  {w_score:g} – {b_score:g}  {UIText.COL_BLACK}"
    draw.text(
        (ix2, header_top + 6),
        score_line,
        font=fonts["section"],
        fill=UITheme.ACCENT_GOLD_RGB,
        anchor="ra",
    )
    draw.text(
        (ix2, status_y),
        f"{w_side_lbl} / {b_side_lbl}",
        font=fonts["caption"],
        fill=UITheme.TEXT_SECONDARY_RGB,
        anchor="ra",
    )

    divider_y = header_top + 64
    draw.line([(ix1, divider_y), (ix2, divider_y)], fill=UITheme.DIVIDER_RGB, width=1)

    # 3B. Phân chia chiều dọc và vẽ Lịch sử nước đi + Gợi ý ChessLLM
    content_top = divider_y + UITheme.SECTION_GAP
    content_bottom = gui.control_top_y - UITheme.SECTION_GAP

    gui.suggestion_rects = []
    if ctrl.hint_enabled:
        sugg_y1, sugg_y2 = content_bottom - 204, content_bottom
        hist_y1, hist_y2 = content_top, sugg_y1 - UITheme.SECTION_GAP
        _render_history_section(
            draw, gui, fonts, (ix1, hist_y1, ix2, hist_y2), is_historical_view
        )
        _render_suggestions_section(draw, gui, fonts, (ix1, sugg_y1, ix2, sugg_y2))
    else:
        _render_history_section(
            draw,
            gui,
            fonts,
            (ix1, content_top, ix2, content_bottom),
            is_historical_view,
        )

    # 3C. Hệ thống nút điều khiển đồng nhất (normal, hover, pressed, disabled, focus)
    for key, label, is_enabled in _get_button_specs(ctrl):
        x1, y1, x2, y2 = gui.buttons[key]
        if gui.pressed_button == key and is_enabled:
            btn_state = "pressed"
        elif gui.hovered_button == key and is_enabled:
            btn_state = "hover"
        else:
            btn_state = "normal"

        bg_col, border_col, txt_col = _resolve_button_style(
            key, ctrl, is_enabled, btn_state
        )
        draw.rounded_rectangle(
            [x1, y1, x2, y2],
            radius=UITheme.BUTTON_RADIUS,
            fill=bg_col,
            outline=border_col,
            width=1,
        )
        if gui.focused_button == key and is_enabled:
            draw.rounded_rectangle(
                [x1 - 2, y1 - 2, x2 + 2, y2 + 2],
                radius=UITheme.BUTTON_RADIUS + 1,
                outline=UITheme.ACCENT_GOLD_RGB,
                width=1,
            )
        draw.text(
            ((x1 + x2) // 2, (y1 + y2) // 2),
            label,
            font=fonts["body_sb"],
            fill=txt_col,
            anchor="mm",
        )

    # Nút trợ giúp phím tắt (?) ở góc dưới bên phải
    h_cx, h_cy, h_r = gui.help_circle
    show_help = gui.help_hovered or gui.help_pinned
    draw.ellipse(
        [h_cx - h_r, h_cy - h_r, h_cx + h_r, h_cy + h_r],
        fill=UITheme.ROW_HOVER_RGB if show_help else UITheme.PANEL_RGB,
        outline=UITheme.ACCENT_GOLD_RGB if show_help else UITheme.BORDER_RGB,
        width=1,
    )
    draw.text(
        (h_cx, h_cy),
        "?",
        font=fonts["caption_sb"],
        fill=UITheme.ACCENT_GOLD_RGB if show_help else UITheme.TEXT_SECONDARY_RGB,
        anchor="mm",
    )

    # 4. Hộp thoại phong quân và popup phím tắt
    promo_overlay_sprites = _render_popups(
        draw, gui, fonts, display_board, is_historical_view, show_help
    )

    out_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    for sx, sy, sprite, c_px in promo_overlay_sprites:
        overlay_sprite(out_bgr, sx, sy, sprite, c_px)

    return out_bgr
