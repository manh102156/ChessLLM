import math
import cv2
import chess

from config import UITheme, UIText
from game.controller import ChessGameController
from game.ui_helpers import (
    Win32WindowHelper,
    TrueTypeFontRenderer,
    build_staunton_master_sprites,
    resize_sprites,
    render_gui_frame,
)


# Lớp quản lý cửa sổ giao diện OpenCV với khả năng co giãn 1:1, trạng thái hover/pressed/focus và xem lại nước đi
class ChessOpenCVGUI:
    DEFAULT_WIN_W = 1366
    DEFAULT_WIN_H = 871
    MIN_WIN_W = 920
    MIN_WIN_H = 600

    # Khởi tạo bộ kết xuất chữ, sprite vector gốc, trạng thái tương tác và bố cục chuẩn 1366x871
    def __init__(self, controller: ChessGameController):
        self.ctrl = controller
        self.font_renderer = TrueTypeFontRenderer()
        self.win32_helper = Win32WindowHelper()

        self.master_sprites = build_staunton_master_sprites()
        self.piece_sprites = {}
        self._promo_sprite_cache = {}

        self.history_scroll_offset = 0
        self.last_history_len = 0
        self.is_dragging_scrollbar = False
        self.scrollbar_hovered = False
        self.scroll_geometry = {}
        self.history_move_rects = []
        self.viewed_ply = None
        self.hovered_history_ply = None

        self.suggestion_rects = []
        self.hovered_hint_idx = None
        self.selected_hint_idx = None

        self.promo_rects = {}
        self.hovered_promo_pt = None

        self.buttons = {}
        self.hovered_button = None
        self.pressed_button = None
        self.focused_button = None
        self.button_order = ["START", "SIDE", "HINT", "UNDO", "SURRENDER", "RESET"]

        self.help_circle = (0, 0, 11)
        self.help_hovered = False
        self.help_pinned = False
        self.needs_redraw = True

        self.SQ_PX = 0
        self._compute_layout(self.DEFAULT_WIN_W, self.DEFAULT_WIN_H)

    # Tính toán động tọa độ bàn cờ 1:1, bảng phải và 2 hàng nút bấm theo kích thước cửa sổ hiện tại
    def _compute_layout(self, win_w: int, win_h: int):
        self.WIN_W = max(self.MIN_WIN_W, int(win_w))
        self.WIN_H = max(self.MIN_WIN_H, int(win_h))

        margin_left = 38
        margin_right = 20
        margin_top = 24
        coord_bottom_h = 47
        col_gap = UITheme.COLUMN_GAP

        # Tại kích thước chuẩn 1366x871: SQ_PX=100, BOARD_PX=800, PANEL_W=488
        if self.WIN_W == self.DEFAULT_WIN_W and self.WIN_H == self.DEFAULT_WIN_H:
            panel_w = 488
            sq_px = 100
        else:
            panel_w = max(340, min(520, int(round(self.WIN_W * 0.357))))
            avail_w = self.WIN_W - margin_left - col_gap - panel_w - margin_right
            avail_h = self.WIN_H - margin_top - coord_bottom_h
            sq_px = max(56, min(avail_w, avail_h) // 8)

        board_px = sq_px * 8
        total_w = margin_left + board_px + col_gap + panel_w + margin_right
        extra_x = max(0, (self.WIN_W - total_w) // 2)
        extra_y = max(0, (self.WIN_H - (margin_top + board_px + coord_bottom_h)) // 2)

        self.MARGIN_LEFT = margin_left + extra_x
        self.MARGIN_TOP = margin_top + extra_y
        self.BOARD_PX = board_px
        self.GAP = col_gap
        self.PANEL_W = panel_w
        self.PANEL_X = self.MARGIN_LEFT + self.BOARD_PX + self.GAP
        self.PANEL_Y1 = self.MARGIN_TOP
        self.PANEL_Y2 = self.MARGIN_TOP + self.BOARD_PX

        if sq_px != self.SQ_PX:
            self.SQ_PX = sq_px
            self.piece_sprites = resize_sprites(self.master_sprites, self.SQ_PX)

        self.help_circle = (self.PANEL_X + self.PANEL_W - 12, self.PANEL_Y2 + 20, 11)
        self._init_control_panel_layout()
        self.needs_redraw = True

    # Trả về bộ sprite đã thu phóng theo kích thước ô của hộp thoại phong quân (64px ở tỉ lệ chuẩn)
    def get_promo_sprites(self, cell_px: int) -> dict:
        if cell_px not in self._promo_sprite_cache:
            self._promo_sprite_cache[cell_px] = resize_sprites(
                self.master_sprites, cell_px
            )
        return self._promo_sprite_cache[cell_px]

    # Định vị 2 hàng nút bấm đồng nhất chiều cao, khoảng cách và bo góc bên trong khung phải
    def _init_control_panel_layout(self):
        pad = UITheme.PANEL_PADDING
        bx_left = self.PANEL_X + pad
        full_w = self.PANEL_W - 2 * pad
        gap_x = UITheme.BUTTON_GAP
        gap_y = UITheme.BUTTON_GAP
        bh = UITheme.BUTTON_HEIGHT

        y_row2 = self.PANEL_Y2 - pad - bh
        y_row1 = y_row2 - gap_y - bh
        self.control_top_y = y_row1

        w_half = (full_w - gap_x) // 2
        w_btn4 = (full_w - 3 * gap_x) // 4

        x_b1 = bx_left
        x_b2 = x_b1 + w_btn4 + gap_x
        x_b3 = x_b2 + w_btn4 + gap_x
        x_b4 = x_b3 + w_btn4 + gap_x

        self.buttons = {
            "START": (bx_left, y_row1, bx_left + w_half, y_row1 + bh),
            "SIDE": (bx_left + w_half + gap_x, y_row1, bx_left + full_w, y_row1 + bh),
            "HINT": (x_b1, y_row2, x_b1 + w_btn4, y_row2 + bh),
            "UNDO": (x_b2, y_row2, x_b2 + w_btn4, y_row2 + bh),
            "SURRENDER": (x_b3, y_row2, x_b3 + w_btn4, y_row2 + bh),
            "RESET": (x_b4, y_row2, bx_left + full_w, y_row2 + bh),
        }

    # Trả về bàn cờ hiển thị: bàn cờ thật nếu đang xem hiện tại, hoặc bản sao chỉ đọc khi xem lại lịch sử
    def get_display_board(self):
        total = len(self.ctrl.board.move_stack)
        if self.viewed_ply is None or self.viewed_ply >= total:
            self.viewed_ply = None
            return self.ctrl.board, False

        replay = chess.Board()
        for move in self.ctrl.board.move_stack[: self.viewed_ply]:
            replay.push(move)
        return replay, True

    # Chuyển đổi chỉ số ô cờ (0..63) sang tọa độ điểm ảnh (x, y) trên màn hình
    def square_to_screen_xy(self, sq: int):
        file_idx, rank_idx = chess.square_file(sq), chess.square_rank(sq)
        col = file_idx if self.ctrl.challenger_color == chess.WHITE else 7 - file_idx
        row = 7 - rank_idx if self.ctrl.challenger_color == chess.WHITE else rank_idx
        return self.MARGIN_LEFT + col * self.SQ_PX, self.MARGIN_TOP + row * self.SQ_PX

    # Chuyển đổi tọa độ click chuột (x, y) trên màn hình về chỉ số ô cờ (0..63)
    def screen_xy_to_square(self, x: int, y: int):
        bx, by = x - self.MARGIN_LEFT, y - self.MARGIN_TOP
        if bx < 0 or bx >= self.BOARD_PX or by < 0 or by >= self.BOARD_PX:
            return None
        col, row = bx // self.SQ_PX, by // self.SQ_PX
        file_idx = col if self.ctrl.challenger_color == chess.WHITE else 7 - col
        rank_idx = 7 - row if self.ctrl.challenger_color == chess.WHITE else row
        return chess.square(file_idx, rank_idx)

    # Tự động đồng bộ vị trí cuộn về nước mới nhất và xóa lựa chọn xem lại khi có nước đi mới
    def _sync_history_scroll(self, total_rows, max_rows):
        curr_plies = len(self.ctrl.san_history)
        if curr_plies != self.last_history_len:
            self.history_scroll_offset = 0
            self.viewed_ply = None
            self.selected_hint_idx = None
            self.last_history_len = curr_plies

        max_offset = max(0, total_rows - max_rows)
        self.history_scroll_offset = max(0, min(self.history_scroll_offset, max_offset))
        return max_offset

    # Cuộn danh sách lịch sử lên/xuống và kích hoạt vẽ lại khung hình
    def scroll_up(self, steps=2):
        max_off = self.scroll_geometry.get("max_offset", 0)
        self.history_scroll_offset = min(max_off, self.history_scroll_offset + steps)
        self.needs_redraw = True

    def scroll_down(self, steps=2):
        self.history_scroll_offset = max(0, self.history_scroll_offset - steps)
        self.needs_redraw = True

    def render_full_frame(self):
        return render_gui_frame(self)

    # Cập nhật vị trí dòng lịch sử dựa trên tọa độ kéo thanh cuộn mảnh
    def _update_scroll_from_mouse_y(self, y):
        if not self.scroll_geometry:
            return
        max_offset = self.scroll_geometry.get("max_offset", 0)
        if max_offset <= 0:
            return

        _, track_y1, _, track_y2 = self.scroll_geometry["track"]
        thumb_h = self.scroll_geometry["thumb_h"]
        usable_h = max(1, (track_y2 - track_y1) - thumb_h)

        clamped_y = max(track_y1, min(y - thumb_h // 2, track_y2 - thumb_h))
        ratio_from_top = (clamped_y - track_y1) / float(usable_h)
        self.history_scroll_offset = int(round((1.0 - ratio_from_top) * max_offset))
        self.needs_redraw = True

    # Cập nhật trạng thái hover của nút bấm, ô phong quân, dòng lịch sử và thẻ gợi ý khi di chuột
    def _update_hover_states(self, x: int, y: int):
        def hit_test(items):
            for key, (x1, y1, x2, y2) in items:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    return key
            return None

        h_cx, h_cy, h_r = self.help_circle
        track = self.scroll_geometry.get("track")
        new_states = {
            "help_hovered": math.hypot(x - h_cx, y - h_cy) <= (h_r + 3),
            "hovered_promo_pt": (
                hit_test(self.promo_rects.items())
                if self.ctrl.pending_promotion is not None
                else None
            ),
            "hovered_button": hit_test(self.buttons.items()),
            "hovered_history_ply": hit_test(self.history_move_rects),
            "hovered_hint_idx": hit_test(self.suggestion_rects),
            "scrollbar_hovered": bool(
                track and track[0] <= x <= track[2] and track[1] <= y <= track[3]
            ),
        }

        for attr, val in new_states.items():
            if getattr(self, attr) != val:
                setattr(self, attr, val)
                self.needs_redraw = True

    # Xử lý toàn bộ sự kiện chuột: hover, pressed, kéo thanh cuộn, chọn nước lịch sử, gợi ý và phong quân
    def on_mouse_event(self, event, x, y, flags, param):
        self.win32_helper.force_arrow_cursor_now()

        if event == cv2.EVENT_MOUSEMOVE:
            self._update_hover_states(x, y)
            if self.is_dragging_scrollbar:
                self._update_scroll_from_mouse_y(y)
            return

        if event == cv2.EVENT_MOUSEWHEEL:
            if flags > 0:
                self.scroll_up(steps=2)
            else:
                self.scroll_down(steps=2)
            return

        if event == cv2.EVENT_LBUTTONUP:
            if self.is_dragging_scrollbar:
                self.is_dragging_scrollbar = False
                self.needs_redraw = True
            if self.pressed_button is not None:
                pressed = self.pressed_button
                self.pressed_button = None
                x1, y1, x2, y2 = self.buttons[pressed]
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.focused_button = pressed
                    self._trigger_button(pressed)
                self.needs_redraw = True
            return

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        self.needs_redraw = True

        # 1. Xử lý click chọn quân trong hộp thoại phong quân đang mở
        if self.ctrl.pending_promotion is not None:
            from_sq, to_sq = self.ctrl.pending_promotion
            for pt, (px1, py1, px2, py2) in self.promo_rects.items():
                if px1 <= x <= px2 and py1 <= y <= py2:
                    self.ctrl.make_move(chess.Move(from_sq, to_sq, promotion=pt))
                    self.promo_rects.clear()
                    self.hovered_promo_pt = None
                    return
            self.ctrl.pending_promotion = None
            self.promo_rects.clear()
            self.hovered_promo_pt = None
            return

        # 2. Nút trợ giúp (?)
        h_cx, h_cy, h_r = self.help_circle
        if math.hypot(x - h_cx, y - h_cy) <= (h_r + 3):
            self.help_pinned = not self.help_pinned
            return
        elif self.help_pinned:
            self.help_pinned = False

        # 3. Kéo thanh cuộn mảnh
        if self.scroll_geometry:
            tx1, ty1, tx2, ty2 = self.scroll_geometry["track"]
            if tx1 <= x <= tx2 and ty1 <= y <= ty2:
                self.is_dragging_scrollbar = True
                self._update_scroll_from_mouse_y(y)
                return

        # 4. Click vào 1 nước đi trong Lịch sử để xem lại thế cờ tương ứng
        for ply_num, (cx1, cy1, cx2, cy2) in self.history_move_rects:
            if cx1 <= x <= cx2 and cy1 <= y <= cy2:
                total = len(self.ctrl.board.move_stack)
                if ply_num >= total or self.viewed_ply == ply_num:
                    self.viewed_ply = None
                else:
                    self.viewed_ply = ply_num
                return

        # 5. Click vào 1 thẻ trong Gợi ý ChessLLM để làm nổi bật mũi tên tương ứng trên bàn cờ
        for idx, (hx1, hy1, hx2, hy2) in self.suggestion_rects:
            if hx1 <= x <= hx2 and hy1 <= y <= hy2:
                self.viewed_ply = None
                self.selected_hint_idx = None if self.selected_hint_idx == idx else idx
                return

        # 6. Nhấn giữ nút điều khiển (thực thi hành động khi nhả chuột để hiển thị trạng thái pressed)
        for key, (x1, y1, x2, y2) in self.buttons.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.pressed_button = key
                return

        # 7. Click vào bàn cờ (nếu đang xem lại lịch sử thì quay về thế cờ hiện tại trước)
        clicked_sq = self.screen_xy_to_square(x, y)
        if clicked_sq is not None:
            if self.viewed_ply is not None:
                self.viewed_ply = None
                return
            self.ctrl.handle_board_click(clicked_sq)

    # Thực thi hành động điều khiển tương ứng với các nút bấm
    def _trigger_button(self, key):
        self.viewed_ply = None
        if key == "START":
            self.ctrl.handle_start_button()
        elif key == "SIDE":
            self.ctrl.toggle_side()
        elif key == "HINT":
            self.ctrl.toggle_hint()
            self.selected_hint_idx = None
        elif key == "UNDO":
            self.ctrl.undo_move()
            self.selected_hint_idx = None
        elif key == "SURRENDER":
            self.ctrl.surrender_game()
        elif key == "RESET":
            self.ctrl.reset_all()
            self.history_scroll_offset = 0
            self.selected_hint_idx = None
        self.needs_redraw = True

    # Kiểm tra thay đổi kích thước cửa sổ và cập nhật lại bố cục giữ nguyên tỉ lệ 1:1 cho bàn cờ
    def _poll_window_resize(self, win_name: str):
        try:
            _, _, cur_w, cur_h = cv2.getWindowImageRect(win_name)
            if cur_w >= self.MIN_WIN_W and cur_h >= self.MIN_WIN_H:
                if abs(cur_w - self.WIN_W) >= 2 or abs(cur_h - self.WIN_H) >= 2:
                    self._compute_layout(cur_w, cur_h)
        except Exception:
            pass

    # Vòng lặp chính duy trì cửa sổ, hỗ trợ thay đổi kích thước, cập nhật AI và lắng nghe phím tắt
    def run(self):
        win_name = UIText.WINDOW_TITLE
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, self.WIN_W, self.WIN_H)
        cv2.imshow(win_name, self.render_full_frame())
        self.needs_redraw = False
        self.win32_helper.center_window(win_name, self.WIN_W, self.WIN_H)
        self.win32_helper.fix_cursor_to_arrow(win_name)
        cv2.setMouseCallback(win_name, self.on_mouse_event)

        hotkey_buttons = {
            32: "START",
            ord("c"): "SIDE",
            ord("f"): "HINT",
            ord("z"): "UNDO",
            ord("g"): "SURRENDER",
            ord("r"): "RESET",
        }

        while True:
            self._poll_window_resize(win_name)

            prev_hints_len = len(self.ctrl.current_hints)
            if self.ctrl.step_update():
                cv2.imshow(win_name, self.render_full_frame())
                cv2.waitKey(1)
                self.ctrl.execute_ai_or_bot_turn()
                self.needs_redraw = True
            elif len(self.ctrl.current_hints) != prev_hints_len:
                self.needs_redraw = True

            timer_running = (
                self.ctrl.hint_enabled
                and self.ctrl.state == "PLAYING"
                and self.ctrl.board.turn == self.ctrl.challenger_color
                and not self.ctrl.current_hints
                and not self.ctrl.pending_promotion
            )
            if self.needs_redraw or timer_running:
                cv2.imshow(win_name, self.render_full_frame())
                self.needs_redraw = False

            key = cv2.waitKey(20) & 0xFF
            if key != 255:
                self.needs_redraw = True
                lower_key = ord(chr(key).lower()) if key < 128 else key
                if key == 27:
                    break
                elif lower_key in hotkey_buttons:
                    self._trigger_button(hotkey_buttons[lower_key])
                elif key == 9:
                    # Phím Tab di chuyển trạng thái focus giữa các nút điều khiển
                    idx = (
                        (self.button_order.index(self.focused_button) + 1)
                        % len(self.button_order)
                        if self.focused_button in self.button_order
                        else 0
                    )
                    self.focused_button = self.button_order[idx]
                elif key == 13 and self.focused_button is not None:
                    self._trigger_button(self.focused_button)
                elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    self.ctrl.set_mode(key - ord("1"))
                    self.history_scroll_offset = 0
                    self.viewed_ply = None
                elif lower_key == ord("w"):
                    self.scroll_up(steps=2)
                elif lower_key == ord("s"):
                    self.scroll_down(steps=2)
            try:
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

        self.ctrl.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
