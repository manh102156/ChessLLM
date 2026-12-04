import random
import chess

from config import Config


# Các hàm tính khoảng cách Chebyshev giữa hai ô và khoảng cách Manhattan tới tâm bàn cờ phục vụ ép Vua tàn cuộc
def chebyshev_dist(sq1: int, sq2: int):
    return max(
        abs(chess.square_file(sq1) - chess.square_file(sq2)),
        abs(chess.square_rank(sq1) - chess.square_rank(sq2)),
    )


def center_manhattan_dist(sq: int):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return max(3 - f, f - 4, 0) + max(3 - r, r - 4, 0)


# Kết hợp phân phối xác suất của mạng ChessGPT với hàm lượng giá chiến thuật và nhìn trước phản đòn 2-ply
def select_tactical_move(board: chess.Board, engine):
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return None

    # Truy vấn Top-10 nước đi từ mạng ChessGPT (dùng nhiệt độ cao T=0.75 ở khai cuộc và T=0.20 từ trung cuộc)
    ply_count = len(board.move_stack)
    temp = 0.75 if ply_count < 10 else 0.20
    llm_candidates = engine.get_top_legal_moves(board, top_k=10, temperature=temp)
    prob_map = {uci_str: prob for uci_str, _, prob in llm_candidates}

    piece_vals = Config.PIECE_VALUES
    center_squares = {chess.E4, chess.D4, chess.E5, chess.D5}

    us = board.turn
    them = not us
    our_mat = sum(len(board.pieces(pt, us)) * val for pt, val in piece_vals.items())
    their_mat = sum(len(board.pieces(pt, them)) * val for pt, val in piece_vals.items())
    is_winning_endgame = (our_mat - their_mat >= 3.0) or (their_mat <= 6.0)

    prev_own_move = board.move_stack[-2] if ply_count >= 2 else None
    scored_moves = []

    # Khởi tạo điểm cơ sở từ xác suất của mô hình Học sâu (nhân hệ số 10) kết hợp điểm ăn quân, phong cấp và vị trí
    for move in legal_moves:
        uci_str = move.uci()
        llm_prob = prob_map.get(uci_str, 0.0)
        score = llm_prob * 10.0

        moving_piece = board.piece_at(move.from_square)
        victim = board.piece_at(move.to_square)
        is_ep = victim is None and board.is_en_passant(move)

        if victim is not None or is_ep:
            v_val = (
                piece_vals[chess.PAWN]
                if is_ep
                else piece_vals.get(victim.piece_type, 1.0)
            )
            a_val = (
                piece_vals.get(moving_piece.piece_type, 1.0) if moving_piece else 1.0
            )
            if board.is_attacked_by(them, move.to_square):
                score += (v_val - a_val * 0.75) * 2.2
            else:
                score += v_val * 2.8

        if move.promotion == chess.QUEEN:
            score += 18.0

        if ply_count < 24 and moving_piece:
            if moving_piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                start_rank = 0 if us == chess.WHITE else 7
                if chess.square_rank(move.from_square) == start_rank:
                    score += 0.65
            if move.to_square in center_squares:
                score += 0.50
            if board.is_castling(move):
                score += 1.40

        if moving_piece and moving_piece.piece_type == chess.PAWN:
            adv = (
                chess.square_rank(move.to_square)
                if us == chess.WHITE
                else (7 - chess.square_rank(move.to_square))
            )
            if ply_count > 20 or is_winning_endgame:
                score += adv * 0.50

        if (
            prev_own_move
            and move.from_square == prev_own_move.to_square
            and move.to_square == prev_own_move.from_square
        ):
            score -= 30.0

        # Giả lập nước đi trên bàn cờ để kiểm tra chiếu hết, phạt lặp nước/hòa cờ, phạt treo quân và ép Vua tàn cuộc
        board.push(move)

        if board.is_checkmate():
            board.pop()
            return move

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_fifty_moves()
        ):
            if our_mat >= their_mat:
                score -= 250.0
        if board.is_repetition(2):
            score -= 150.0

        if board.is_check():
            score += 1.3

        if moving_piece and moving_piece.piece_type != chess.KING:
            p_val = piece_vals.get(moving_piece.piece_type, 1.0)
            if board.is_attacked_by(them, move.to_square):
                if not board.is_attacked_by(us, move.to_square):
                    score -= p_val * 2.8
                else:
                    score -= p_val * 0.9

            threat_bonus = 0.0
            for sq in board.attacks(move.to_square):
                target_p = board.piece_at(sq)
                if (
                    target_p
                    and target_p.color == them
                    and target_p.piece_type
                    in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
                ):
                    t_val = piece_vals.get(target_p.piece_type, 1.0)
                    if t_val > p_val or not board.is_attacked_by(them, sq):
                        threat_bonus += t_val * 0.22
            score += min(threat_bonus, 2.5)

        if is_winning_endgame:
            enemy_king_sq = board.king(them)
            our_king_sq = board.king(us)
            if enemy_king_sq is not None and our_king_sq is not None:
                score += center_manhattan_dist(enemy_king_sq) * 0.60
                king_dist = chebyshev_dist(our_king_sq, enemy_king_sq)
                score += (8 - king_dist) * 0.35
                enemy_mobility = board.legal_moves.count()
                score += max(0, 20 - enemy_mobility) * 0.18

        board.pop()
        scored_moves.append((score, llm_prob, move))

    # 1. Sắp xếp sơ bộ theo điểm 1-ply
    scored_moves.sort(key=lambda item: item[0], reverse=True)

    # 2. Nhìn trước 1 nước phản đòn mạnh nhất của đối phương cho Top-5 ứng viên (Selective 2-ply)
    top_k_check = min(5, len(scored_moves))
    refined_top = []
    for score, llm_prob, move in scored_moves[:top_k_check]:
        board.push(move)
        worst_reply_penalty = 0.0
        if not board.is_game_over():
            for opp_move in board.legal_moves:
                reply_pen = 0.0
                if board.is_capture(opp_move):
                    victim = board.piece_at(opp_move.to_square)
                    attacker = board.piece_at(opp_move.from_square)
                    v_val = (
                        piece_vals[chess.PAWN]
                        if (victim is None and board.is_en_passant(opp_move))
                        else (piece_vals.get(victim.piece_type, 1.0) if victim else 1.0)
                    )
                    a_val = (
                        piece_vals.get(attacker.piece_type, 1.0) if attacker else 1.0
                    )
                    if not board.is_attacked_by(us, opp_move.to_square):
                        reply_pen = v_val * 2.5
                    elif v_val > a_val:
                        reply_pen = (v_val - a_val) * 2.0
                if opp_move.promotion == chess.QUEEN:
                    reply_pen += 15.0
                board.push(opp_move)
                if board.is_checkmate():
                    reply_pen = 500.0
                elif board.is_check():
                    reply_pen += 1.0
                board.pop()
                if reply_pen > worst_reply_penalty:
                    worst_reply_penalty = reply_pen
        board.pop()
        refined_top.append((score - worst_reply_penalty, llm_prob, move))

    scored_moves[:top_k_check] = refined_top
    scored_moves.sort(key=lambda item: item[0], reverse=True)

    # 3. Lấy mẫu xác suất có trọng số ở 12 nước đầu giúp đa dạng hóa khai cuộc của LLM
    if ply_count < 12 and len(scored_moves) >= 2:
        top_score = scored_moves[0][0]
        viable = [
            (sc, pr, mv)
            for sc, pr, mv in scored_moves[:4]
            if (top_score - sc) <= 2.2 and pr >= 0.04
        ]
        if len(viable) >= 2:
            weights = [max(pr, 0.05) ** 0.75 for _, pr, _ in viable]
            return random.choices([mv for _, _, mv in viable], weights=weights, k=1)[0]

    return scored_moves[0][2]
