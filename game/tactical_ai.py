import random
import chess

from config import Config


# Cấu hình 4 cấp độ khó chuẩn cho người chơi (khớp lộ trình Giai đoạn 2)
DIFFICULTY_PROFILES = {
    "beginner": {
        "label": "Người mới",
        "elo_estimate": "950 - 1100",
        "temperature": 1.15,
        "top_k": 8,
        "search_mode": "none",
    },
    "amateur": {
        "label": "Nghiệp dư",
        "elo_estimate": "1300 - 1450",
        "temperature": 0.65,
        "top_k": 5,
        "search_mode": "1ply",
    },
    "club": {
        "label": "Câu lạc bộ",
        "elo_estimate": "1600 - 1750",
        "temperature": 0.30,
        "top_k": 6,
        "search_mode": "2ply",
    },
    "max": {
        "label": "Tối đa",
        "elo_estimate": "1800 - 2000",
        "temperature": 0.15,
        "top_k": 8,
        "search_mode": "alphabeta_3ply",
    },
}


# Bảng điểm vị trí quân (Piece-Square Tables, tính theo đơn vị centipawn, góc nhìn quân Trắng a1..h8)
_PST_PAWN = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 22, 22,  0,  0,  0,
     5,  5, 10, 27, 27, 10,  5,  5,
    10, 10, 20, 32, 32, 20, 10, 10,
    50, 50, 50, 55, 55, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0,
]

_PST_KNIGHT = [
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -30,  5, 12, 15, 15, 12,  5,-30,
   -30,  5, 15, 22, 22, 15,  5,-30,
   -30,  5, 15, 22, 22, 15,  5,-30,
   -30,  5, 12, 15, 15, 12,  5,-30,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50,
]

_PST_BISHOP = [
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  0, 12, 14, 14, 12,  0,-10,
   -10,  5, 12, 14, 14, 12,  5,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -20,-10,-10,-10,-10,-10,-10,-20,
]

_PST_ROOK = [
     0,  0,  5, 10, 10,  5,  0,  0,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     5, 12, 12, 12, 12, 12, 12,  5,
     0,  0,  0,  5,  5,  0,  0,  0,
]

_PST_QUEEN = [
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -10,  5,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  8,  8,  5,  0, -5,
     0,  0,  5,  8,  8,  5,  0, -5,
   -10,  0,  5,  5,  5,  5,  0,-10,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20,
]

_PST_KING_MID = [
    20, 30, 10,  0,  0, 10, 30, 20,
    20, 20,  0,  0,  0,  0, 20, 20,
   -10,-20,-20,-20,-20,-20,-20,-10,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
]

_PST_MAP = {
    chess.PAWN: _PST_PAWN,
    chess.KNIGHT: _PST_KNIGHT,
    chess.BISHOP: _PST_BISHOP,
    chess.ROOK: _PST_ROOK,
    chess.QUEEN: _PST_QUEEN,
    chess.KING: _PST_KING_MID,
}

_MAT_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

_MATE_SCORE = 100000


def chebyshev_dist(sq1: int, sq2: int) -> int:
    return max(
        abs(chess.square_file(sq1) - chess.square_file(sq2)),
        abs(chess.square_rank(sq1) - chess.square_rank(sq2)),
    )


def center_manhattan_dist(sq: int) -> int:
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return max(3 - f, f - 4, 0) + max(3 - r, r - 4, 0)


# Hàm lượng giá tĩnh (Material + PST + ép Vua tàn cuộc), trả điểm theo góc nhìn bên đang đến lượt đi
def evaluate_board_cp(board: chess.Board) -> int:
    if board.is_checkmate():
        return -_MATE_SCORE
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.can_claim_fifty_moves()
        or board.is_repetition(2)
    ):
        return 0

    white_score = 0
    black_score = 0
    white_mat = 0
    black_mat = 0

    for pt, base_val in _MAT_CP.items():
        pst = _PST_MAP[pt]
        for sq in board.pieces(pt, chess.WHITE):
            white_mat += base_val
            white_score += base_val + pst[sq]
        for sq in board.pieces(pt, chess.BLACK):
            black_mat += base_val
            black_score += base_val + pst[chess.square_mirror(sq)]

    # Ép Vua tàn cuộc khi chênh lệch vật chất rõ rệt (>= 300 cp)
    if abs(white_mat - black_mat) >= 300:
        wk = board.king(chess.WHITE)
        bk = board.king(chess.BLACK)
        if wk is not None and bk is not None:
            if white_mat > black_mat:
                white_score += center_manhattan_dist(bk) * 14 + (8 - chebyshev_dist(wk, bk)) * 8
            else:
                black_score += center_manhattan_dist(wk) * 14 + (8 - chebyshev_dist(wk, bk)) * 8

    diff = white_score - black_score
    return diff if board.turn == chess.WHITE else -diff


# Sắp xếp thứ tự nước đi ưu tiên MVV-LVA, phong cấp và chiếu để Alpha-Beta cắt tỉa tối đa
def _move_order_key(board: chess.Board, move: chess.Move) -> int:
    score = 0
    if move.promotion == chess.QUEEN:
        score += 9000
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        v_val = _MAT_CP.get(victim.piece_type, 100) if victim else 100
        a_val = _MAT_CP.get(attacker.piece_type, 100) if attacker else 100
        score += 10 * v_val - a_val
    if board.gives_check(move):
        score += 400
    return score


# Quiescence search nông (chỉ xét các nước ăn quân lợi thế ở nút lá để tránh hiệu ứng đường chân trời)
def _quiesce(board: chess.Board, alpha: int, beta: int, q_depth: int = 2) -> int:
    stand_pat = evaluate_board_cp(board)
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat
    if q_depth <= 0 or board.is_game_over():
        return alpha

    tactical_moves = [
        m for m in board.legal_moves if board.is_capture(m) or m.promotion == chess.QUEEN
    ]
    tactical_moves.sort(key=lambda m: _move_order_key(board, m), reverse=True)

    for move in tactical_moves[:8]:
        board.push(move)
        score = -_quiesce(board, -beta, -alpha, q_depth - 1)
        board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


# Tìm kiếm Negamax + cắt tỉa Alpha-Beta có chọn lọc nhánh (tối đa top_branch nước tại nút trong)
def _alphabeta(
    board: chess.Board, depth: int, alpha: int, beta: int, max_branch: int = 12
) -> int:
    if board.is_checkmate():
        return -_MATE_SCORE - depth
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.can_claim_fifty_moves()
        or board.is_repetition(2)
    ):
        return 0
    if depth <= 0:
        return _quiesce(board, alpha, beta, q_depth=2)

    moves = list(board.legal_moves)
    moves.sort(key=lambda m: _move_order_key(board, m), reverse=True)

    # Giữ toàn bộ nước ăn quân/chiếu/phong cấp + top nước yên tĩnh đến ngưỡng max_branch
    selected = []
    quiet_count = 0
    for m in moves:
        is_tactical = board.is_capture(m) or m.promotion is not None or board.gives_check(m)
        if is_tactical:
            selected.append(m)
        elif quiet_count < max_branch:
            selected.append(m)
            quiet_count += 1
        if len(selected) >= max_branch + 6:
            break

    best = -_MATE_SCORE - 100
    for move in selected:
        board.push(move)
        score = -_alphabeta(board, depth - 1, -beta, -alpha, max_branch=max_branch)
        board.pop()
        if score > best:
            best = score
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break
    return best


# Chế độ 1: Người mới (thuần Masked Softmax lấy mẫu có trọng số từ Top-8)
def _select_beginner_move(board: chess.Board, engine, top_k: int, temperature: float):
    candidates = engine.get_top_legal_moves(board, top_k=top_k, temperature=temperature)
    if not candidates:
        return next(iter(board.legal_moves), None)
    moves = [chess.Move.from_uci(uci) for uci, _, _ in candidates]
    weights = [max(prob, 0.01) for _, _, prob in candidates]
    return random.choices(moves, weights=weights, k=1)[0]


# Chế độ 2 & 3: Nghiệp dư (1-ply) và Câu lạc bộ (Selective 2-ply)
def _select_heuristic_or_2ply(
    board: chess.Board, engine, top_k: int, temperature: float, use_2ply: bool
):
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return None

    llm_candidates = engine.get_top_legal_moves(
        board, top_k=max(top_k, 8), temperature=temperature
    )
    prob_map = {uci: prob for uci, _, prob in llm_candidates}
    piece_vals = Config.PIECE_VALUES
    us, them = board.turn, not board.turn
    our_mat = sum(len(board.pieces(pt, us)) * val for pt, val in piece_vals.items())
    their_mat = sum(len(board.pieces(pt, them)) * val for pt, val in piece_vals.items())

    scored = []
    for move in legal_moves:
        llm_prob = prob_map.get(move.uci(), 0.0)
        score = llm_prob * 10.0

        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if victim is not None or (victim is None and board.is_en_passant(move)):
            v_val = piece_vals[chess.PAWN] if victim is None else piece_vals.get(victim.piece_type, 1.0)
            a_val = piece_vals.get(attacker.piece_type, 1.0) if attacker else 1.0
            score += (v_val - a_val * 0.75) * 2.2 if board.is_attacked_by(them, move.to_square) else v_val * 2.8
        if move.promotion == chess.QUEEN:
            score += 18.0

        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move
        if (board.is_stalemate() or board.is_repetition(2)) and our_mat >= their_mat:
            score -= 200.0
        if attacker and attacker.piece_type != chess.KING and board.is_attacked_by(them, move.to_square):
            p_val = piece_vals.get(attacker.piece_type, 1.0)
            score -= p_val * (2.6 if not board.is_attacked_by(us, move.to_square) else 0.8)
        board.pop()
        scored.append((score, llm_prob, move))

    scored.sort(key=lambda item: item[0], reverse=True)

    if use_2ply:
        check_n = min(top_k, len(scored))
        refined = []
        for score, llm_prob, move in scored[:check_n]:
            board.push(move)
            worst_pen = 0.0
            if not board.is_game_over():
                for opp in board.legal_moves:
                    pen = 0.0
                    if board.is_capture(opp):
                        v = board.piece_at(opp.to_square)
                        a = board.piece_at(opp.from_square)
                        vv = piece_vals.get(v.piece_type, 1.0) if v else 1.0
                        av = piece_vals.get(a.piece_type, 1.0) if a else 1.0
                        pen = vv * 2.5 if not board.is_attacked_by(us, opp.to_square) else max(0.0, (vv - av) * 2.0)
                    board.push(opp)
                    if board.is_checkmate():
                        pen = 500.0
                    board.pop()
                    if pen > worst_pen:
                        worst_pen = pen
            board.pop()
            refined.append((score - worst_pen, llm_prob, move))
        scored[:check_n] = refined
        scored.sort(key=lambda item: item[0], reverse=True)

    return scored[0][2]


# Chế độ 4: Tối đa (Policy-Guided Alpha-Beta 3-ply + Piece-Square Tables)
def _select_alphabeta_3ply(board: chess.Board, engine, top_k: int, temperature: float):
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return None
    if len(legal_moves) == 1:
        return legal_moves[0]

    ply_count = len(board.move_stack)
    eff_temp = 0.55 if ply_count < 8 else temperature
    llm_candidates = engine.get_top_legal_moves(
        board, top_k=max(top_k, 10), temperature=eff_temp
    )
    prob_map = {uci: prob for uci, _, prob in llm_candidates}

    # Gộp Top-K của ChessGPT với các nước chiếu hết/ăn quân/phong cấp để không bỏ sót chiến thuật
    candidate_set = {}
    for uci, _, prob in llm_candidates[:top_k]:
        mv = chess.Move.from_uci(uci)
        if mv in legal_moves:
            candidate_set[uci] = (mv, prob)

    for mv in legal_moves:
        if board.gives_check(mv) or mv.promotion == chess.QUEEN:
            candidate_set.setdefault(mv.uci(), (mv, prob_map.get(mv.uci(), 0.0)))
        elif board.is_capture(mv):
            victim = board.piece_at(mv.to_square)
            attacker = board.piece_at(mv.from_square)
            v_val = _MAT_CP.get(victim.piece_type, 100) if victim else 100
            a_val = _MAT_CP.get(attacker.piece_type, 100) if attacker else 100
            if v_val >= a_val or not board.is_attacked_by(not board.turn, mv.to_square):
                candidate_set.setdefault(mv.uci(), (mv, prob_map.get(mv.uci(), 0.0)))

    candidates = list(candidate_set.values())
    candidates.sort(
        key=lambda item: item[1] * 250.0 + _move_order_key(board, item[0]) * 0.05,
        reverse=True,
    )

    scored_root = []
    alpha = -_MATE_SCORE - 100
    beta = _MATE_SCORE + 100

    for move, llm_prob in candidates[:14]:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move

        # Tìm kiếm sâu thêm 2 ply (tổng 3 ply kể từ nước gốc) kèm Quiescence 2 ply ở lá
        ab_score = -_alphabeta(board, depth=2, alpha=-beta, beta=-alpha, max_branch=10)
        board.pop()

        # Cộng điểm tiên nghiệm (prior) của ChessGPT (tối đa +90 cp) để định hướng vị trí kiểu Đại kiện tướng
        total_score = ab_score + int(round(llm_prob * 90.0))
        scored_root.append((total_score, llm_prob, move))
        if total_score > alpha:
            alpha = total_score

    scored_root.sort(key=lambda item: item[0], reverse=True)

    # Đa dạng nhẹ ở 8 nước khai cuộc nếu có nhiều nhánh gần bằng điểm nhau
    if ply_count < 8 and len(scored_root) >= 2:
        top_sc = scored_root[0][0]
        viable = [
            (sc, pr, mv)
            for sc, pr, mv in scored_root[:3]
            if (top_sc - sc) <= 35 and pr >= 0.08
        ]
        if len(viable) >= 2:
            weights = [max(pr, 0.05) for _, pr, _ in viable]
            return random.choices([mv for _, _, mv in viable], weights=weights, k=1)[0]

    return scored_root[0][2]


# Hàm điều phối chọn nước đi theo cấp độ khó ('beginner' | 'amateur' | 'club' | 'max')
def select_tactical_move(board: chess.Board, engine, difficulty: str = "max"):
    profile = DIFFICULTY_PROFILES.get(difficulty, DIFFICULTY_PROFILES["max"])
    mode = profile["search_mode"]
    temp = profile["temperature"]
    top_k = profile["top_k"]

    if mode == "none":
        return _select_beginner_move(board, engine, top_k=top_k, temperature=temp)
    if mode == "1ply":
        return _select_heuristic_or_2ply(
            board, engine, top_k=top_k, temperature=temp, use_2ply=False
        )
    if mode == "2ply":
        return _select_heuristic_or_2ply(
            board, engine, top_k=top_k, temperature=temp, use_2ply=True
        )
    return _select_alphabeta_3ply(board, engine, top_k=top_k, temperature=temp)
