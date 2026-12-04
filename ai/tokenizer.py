import os
import json
import chess


# Lớp bộ mã hóa từ vựng ánh xạ hai chiều giữa ký hiệu nước đi chuẩn UCI và chỉ số Token ID
class ChessTokenizer:
    # Các token điều khiển đặc biệt trong từ điển cờ vua
    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"

    # Khởi tạo từ điển ánh xạ chiều thuận (token_to_id), chiều nghịch (id_to_token) và xây dựng bộ từ vựng
    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}
        self._build_complete_chess_vocab()

    # Xây dựng không gian từ vựng tĩnh gồm các token điều khiển, dịch chuyển trên lưới 8x8 và phong cấp Tốt
    def _build_complete_chess_vocab(self):
        special_tokens = [self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]
        moves_set = set()

        # Sinh toàn bộ cặp tọa độ điểm đầu - điểm cuối khả dĩ trên bàn cờ 64 ô
        squares = [chess.square_name(sq) for sq in chess.SQUARES]
        for from_sq in squares:
            for to_sq in squares:
                if from_sq != to_sq:
                    moves_set.add(f"{from_sq}{to_sq}")

        # Sinh bổ sung các biến nước đi phong cấp Tốt (Hậu, Xe, Tượng, Mã) ở hàng ngang cuối của hai bên
        files = "abcdefgh"
        for i, f_from in enumerate(files):
            for di in [-1, 0, 1]:
                if 0 <= i + di < 8:
                    f_to = files[i + di]
                    for promo in ["q", "r", "b", "n"]:
                        moves_set.add(f"{f_from}7{f_to}8{promo}")
                        moves_set.add(f"{f_from}2{f_to}1{promo}")

        # Sắp xếp cố định thứ tự từ điển và gán định danh số nguyên (Token ID) duy nhất cho từng nước đi
        for idx, token in enumerate(special_tokens + sorted(list(moves_set))):
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

    # Trả về chỉ số ID của token đặc biệt (<PAD>, <BOS>, <EOS>) và tổng kích thước không gian từ vựng đầu ra/vào của mạng
    @property
    def pad_id(self):
        return self.token_to_id[self.PAD_TOKEN]

    @property
    def bos_id(self):
        return self.token_to_id[self.BOS_TOKEN]

    @property
    def eos_id(self):
        return self.token_to_id[self.EOS_TOKEN]

    @property
    def vocab_size(self):
        return len(self.token_to_id)

    # Chuyển đổi chuỗi nước đi UCI của một ván cờ thành chuỗi số nguyên kèm token <BOS> và <EOS>
    def encode_game(self, uci_moves):
        ids = [self.bos_id]
        ids.extend(self.token_to_id[m] for m in uci_moves if m in self.token_to_id)
        ids.append(self.eos_id)
        return ids

    # Xuất và lưu trữ bảng ánh xạ từ điển ra file định dạng JSON tại thư mục checkpoint
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.token_to_id, f, indent=2)

    # Khôi phục đối tượng bộ mã hóa và bảng ánh xạ hai chiều từ file từ điển JSON đã lưu
    @classmethod
    def load(cls, path):
        tokenizer = cls()
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                tokenizer.token_to_id = json.load(f)
                tokenizer.id_to_token = {
                    int(v): k for k, v in tokenizer.token_to_id.items()
                }
        return tokenizer
