#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define EXPORT_API extern "C" __declspec(dllexport)
#else
#define EXPORT_API extern "C" __attribute__((visibility("default")))
#endif

namespace chess_core {

using U64 = uint64_t;

enum Color : int { WHITE = 0, BLACK = 1 };
enum PieceType : int { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5, NO_PIECE = 6 };

enum MoveFlag : uint8_t {
    MF_QUIET = 0,
    MF_DOUBLE_PAWN = 1,
    MF_KING_CASTLE = 2,
    MF_QUEEN_CASTLE = 3,
    MF_CAPTURE = 4,
    MF_EP_CAPTURE = 5,
    MF_PROMO_N = 8,
    MF_PROMO_B = 9,
    MF_PROMO_R = 10,
    MF_PROMO_Q = 11,
    MF_PROMO_CAP_N = 12,
    MF_PROMO_CAP_B = 13,
    MF_PROMO_CAP_R = 14,
    MF_PROMO_CAP_Q = 15
};

struct Move {
    uint16_t data = 0;

    Move() = default;
    Move(int from, int to, int flag = 0)
        : data(static_cast<uint16_t>((from & 63) | ((to & 63) << 6) | ((flag & 15) << 12))) {}

    inline int from() const { return data & 63; }
    inline int to() const { return (data >> 6) & 63; }
    inline int flag() const { return (data >> 12) & 15; }
    inline bool is_capture() const { return (flag() & 4) != 0; }
    inline bool is_promo() const { return (flag() & 8) != 0; }
    inline int promo_piece() const {
        if (!is_promo()) return NO_PIECE;
        return KNIGHT + (flag() & 3);
    }
    inline bool empty() const { return data == 0; }
    inline bool operator==(const Move& o) const { return data == o.data; }
    inline bool operator!=(const Move& o) const { return data != o.data; }
};

struct MoveList {
    Move moves[256];
    int count = 0;
    inline void push(Move m) { moves[count++] = m; }
};

struct Undo {
    int captured = NO_PIECE;
    int castling = 0;
    int ep_sq = -1;
    int halfmove = 0;
    U64 hash = 0;
};

static inline int ctz64(U64 x) { return __builtin_ctzll(x); }
static inline int popcount64(U64 x) { return __builtin_popcountll(x); }
static inline int pop_lsb(U64& x) {
    int sq = ctz64(x);
    x &= x - 1;
    return sq;
}

static U64 KNIGHT_ATK[64];
static U64 KING_ATK[64];
static U64 PAWN_ATK[2][64];
static U64 FILE_MASK[8];
static U64 PASSED_MASK[2][64];

static U64 ZOB_PIECE[2][6][64];
static U64 ZOB_CASTLE[16];
static U64 ZOB_EP[9];
static U64 ZOB_SIDE;

static const int MG_VAL[6] = {82, 337, 365, 477, 1025, 0};
static const int EG_VAL[6] = {94, 281, 297, 512, 936, 0};
static const int PHASE_INC[6] = {0, 1, 1, 2, 4, 0};
static const int MAT_SIMPLE[7] = {100, 320, 330, 500, 900, 20000, 0};

static const int MG_PST_RAW[6][64] = {
    {  0,   0,   0,   0,   0,   0,   0,   0,
     -35,  -1, -20, -23, -15,  24,  38, -22,
     -26,  -4,  -4, -10,   3,   3,  33, -12,
     -27,  -2,  -5,  12,  17,   6,  10, -25,
     -14,  13,   6,  21,  23,  12,  17, -23,
      -6,   7,  26,  31,  65,  56,  25, -20,
      98, 134,  61,  95,  68, 126,  34, -11,
       0,   0,   0,   0,   0,   0,   0,   0},
    {-105, -21, -58, -33, -17, -28, -19, -23,
      -29, -53, -12,  -3,  -1,  18, -14, -19,
      -23,  -9,  12,  10,  19,  17,  25, -16,
      -13,   4,  16,  13,  28,  19,  21,  -8,
       -9,  17,  19,  53,  37,  69,  18,  22,
      -47,  60,  37,  65,  84, 129,  73,  44,
      -73, -41,  72,  36,  23,  62,   7, -17,
     -167, -89, -34, -49,  61, -97, -15,-107},
    {-33,  -3, -14, -21, -13, -12, -39, -21,
       4,  15,  16,   0,   7,  21,  33,   1,
       0,  15,  15,  15,  14,  27,  18,  10,
      -6,  13,  13,  26,  34,  12,  10,   4,
      -4,   5,  19,  50,  37,  37,   7,  -2,
     -16,  37,  43,  40,  35,  50,  37,  -2,
     -26,  16, -18, -13,  30,  59,  18, -47,
     -29,   4, -82, -37, -25, -42,   7,  -8},
    {-19, -13,   1,  17,  16,   7, -37, -26,
     -44, -16, -20,  -9,  -1,  11,  -6, -71,
     -45, -25, -16, -17,   3,   0,  -5, -33,
     -36, -26, -12,  -1,   9,  -7,   6, -23,
     -24, -11,   7,  26,  24,  35,  -8, -20,
      -5,  19,  26,  36,  17,  45,  61,  16,
      27,  32,  58,  62,  80,  67,  26,  44,
      32,  42,  32,  51,  63,   9,  31,  43},
    { -1, -18,  -9,  10, -15, -25, -31, -50,
     -35,  -8,  11,   2,   8,  15,  -3,   1,
     -14,   2, -11,  -2,  -5,   2,  14,   5,
      -9, -26,  -9, -10,  -2,  -4,   3,  -3,
     -27, -27, -16, -16,  -1,  17,  -2,   1,
     -13, -17,   7,   8,  29,  56,  47,  57,
     -24, -39,  -5,   1, -16,  57,  28,  54,
     -28,   0,  29,  12,  59,  44,  43,  45},
    {-15,  36,  12, -54,   8, -28,  24,  14,
       1,   7,  -8, -64, -43, -16,   9,   8,
     -14, -14, -22, -46, -44, -30, -15, -27,
     -49,  -1, -27, -39, -46, -44, -33, -51,
     -17, -20, -12, -27, -30, -25, -14, -36,
      -9,  24,   2, -16, -20,   6,  22, -22,
      29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -65,  23,  16, -15, -56, -34,   2,  13}
};

static const int EG_PST_RAW[6][64] = {
    {  0,   0,   0,   0,   0,   0,   0,   0,
      13,   8,   8,  10,  13,   0,   2,  -7,
       4,   7,  -6,   1,   0,  -5,  -1,  -8,
      13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      32,  24,  13,   5,  -2,   4,  17,  17,
      94, 100,  85,  67,  56,  53,  82,  84,
     178, 173, 158, 134, 147, 132, 165, 187,
       0,   0,   0,   0,   0,   0,   0,   0},
    {-29, -51, -23, -15, -22, -18, -50, -64,
     -42, -20, -10,  -5,  -2, -20, -23, -44,
     -23,  -3,  -1,  15,  10,  -3, -20, -22,
     -18,  -6,  16,  25,  16,  17,   4, -18,
     -17,   3,  22,  22,  22,  11,   8, -18,
     -24, -20,  10,   9,  -1,  -9, -19, -41,
     -25,  -8, -25,  -2,  -9, -25, -24, -52,
     -58, -38, -13, -28, -31, -27, -63, -99},
    {-23,  -9, -23,  -5,  -9, -16,  -5, -17,
     -14, -18,  -7,  -1,   4,  -9, -15, -27,
     -12,  -3,   8,  10,  13,   3,  -7, -15,
      -6,   3,  13,  19,   7,  10,  -3,  -9,
      -3,   9,  12,   9,  14,  10,   3,   2,
       2,  -8,   0,  -1,  -2,   6,   0,   4,
      -8,  -4,   7, -12,  -3, -13,  -4, -14,
     -14, -21, -11,  -8,  -7,  -9, -17, -24},
    { -9,   2,   3,  -1,  -5, -13,   4, -20,
      -6,  -6,   0,   2,  -9,  -9, -11,  -3,
      -4,   0,  -5,  -1,  -7, -12,  -8, -16,
       3,   5,   8,   4,  -5,  -6,  -8, -11,
       4,   3,  13,   1,   2,   1,  -1,   2,
       7,   7,   7,   5,   4,  -3,  -5,  -3,
      11,  13,  13,  11,  -3,   3,   8,   3,
      13,  10,  18,  15,  12,  12,   8,   5},
    {-33, -28, -22, -43,  -5, -32, -20, -41,
     -22, -23, -30, -16, -16, -23, -36, -32,
     -16, -27,  15,   6,   9,  17,  10,   5,
     -18,  28,  19,  47,  31,  34,  39,  23,
       3,  22,  24,  45,  57,  40,  57,  36,
     -20,   6,   9,  49,  47,  35,  19,   9,
     -17,  20,  32,  41,  58,  25,  30,   0,
      -9,  22,  22,  27,  27,  19,  10,  20},
    {-53, -34, -21, -11, -28, -14, -24, -43,
     -27, -11,   4,  13,  14,   4,  -5, -17,
     -19,  -3,  11,  21,  23,  16,   7,  -9,
     -18,  -4,  21,  24,  27,  23,   9, -11,
      -8,  22,  24,  27,  26,  33,  26,   3,
      10,  17,  23,  15,  20,  45,  44,  13,
     -12,  17,  14,  17,  17,  38,  23,  11,
     -74, -35, -18, -18, -11,  15,   4, -17}
};

static int MG_TABLE[2][6][64];
static int EG_TABLE[2][6][64];
static const int PASSED_BONUS_EG[8] = {0, 10, 18, 32, 55, 95, 155, 0};

static bool TABLES_INIT = false;

static U64 splitmix64(U64& state) {
    U64 z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_tables() {
    if (TABLES_INIT) return;
    TABLES_INIT = true;

    for (int f = 0; f < 8; ++f) {
        U64 m = 0;
        for (int r = 0; r < 8; ++r) m |= (1ULL << (r * 8 + f));
        FILE_MASK[f] = m;
    }

    const int kn_dr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    const int kn_df[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    const int kg_dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int kg_df[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, f = sq & 7;
        U64 ka = 0, ga = 0;
        for (int i = 0; i < 8; ++i) {
            int nr = r + kn_dr[i], nf = f + kn_df[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) ka |= (1ULL << (nr * 8 + nf));
            int kr = r + kg_dr[i], kf = f + kg_df[i];
            if (kr >= 0 && kr < 8 && kf >= 0 && kf < 8) ga |= (1ULL << (kr * 8 + kf));
        }
        KNIGHT_ATK[sq] = ka;
        KING_ATK[sq] = ga;

        U64 wp = 0, bp = 0;
        if (r < 7) {
            if (f > 0) wp |= (1ULL << ((r + 1) * 8 + (f - 1)));
            if (f < 7) wp |= (1ULL << ((r + 1) * 8 + (f + 1)));
        }
        if (r > 0) {
            if (f > 0) bp |= (1ULL << ((r - 1) * 8 + (f - 1)));
            if (f < 7) bp |= (1ULL << ((r - 1) * 8 + (f + 1)));
        }
        PAWN_ATK[WHITE][sq] = wp;
        PAWN_ATK[BLACK][sq] = bp;

        U64 adj = FILE_MASK[f];
        if (f > 0) adj |= FILE_MASK[f - 1];
        if (f < 7) adj |= FILE_MASK[f + 1];
        U64 ahead_w = 0, ahead_b = 0;
        for (int rr = r + 1; rr < 8; ++rr) ahead_w |= (0xFFULL << (rr * 8));
        for (int rr = 0; rr < r; ++rr) ahead_b |= (0xFFULL << (rr * 8));
        PASSED_MASK[WHITE][sq] = adj & ahead_w;
        PASSED_MASK[BLACK][sq] = adj & ahead_b;
    }

    for (int pt = 0; pt < 6; ++pt) {
        for (int sq = 0; sq < 64; ++sq) {
            MG_TABLE[WHITE][pt][sq] = MG_VAL[pt] + MG_PST_RAW[pt][sq];
            EG_TABLE[WHITE][pt][sq] = EG_VAL[pt] + EG_PST_RAW[pt][sq];
            int msq = sq ^ 56;
            MG_TABLE[BLACK][pt][sq] = MG_VAL[pt] + MG_PST_RAW[pt][msq];
            EG_TABLE[BLACK][pt][sq] = EG_VAL[pt] + EG_PST_RAW[pt][msq];
        }
    }

    U64 seed = 0x20261209C5E55ULL;
    for (int c = 0; c < 2; ++c)
        for (int pt = 0; pt < 6; ++pt)
            for (int sq = 0; sq < 64; ++sq)
                ZOB_PIECE[c][pt][sq] = splitmix64(seed);
    for (int i = 0; i < 16; ++i) ZOB_CASTLE[i] = splitmix64(seed);
    for (int i = 0; i < 9; ++i) ZOB_EP[i] = splitmix64(seed);
    ZOB_SIDE = splitmix64(seed);
}

static inline U64 bishop_attacks(int sq, U64 occ) {
    U64 atk = 0;
    int r = sq >> 3, f = sq & 7;
    for (int nr = r + 1, nf = f + 1; nr < 8 && nf < 8; ++nr, ++nf) {
        U64 b = 1ULL << (nr * 8 + nf);
        atk |= b;
        if (occ & b) break;
    }
    for (int nr = r + 1, nf = f - 1; nr < 8 && nf >= 0; ++nr, --nf) {
        U64 b = 1ULL << (nr * 8 + nf);
        atk |= b;
        if (occ & b) break;
    }
    for (int nr = r - 1, nf = f + 1; nr >= 0 && nf < 8; --nr, ++nf) {
        U64 b = 1ULL << (nr * 8 + nf);
        atk |= b;
        if (occ & b) break;
    }
    for (int nr = r - 1, nf = f - 1; nr >= 0 && nf >= 0; --nr, --nf) {
        U64 b = 1ULL << (nr * 8 + nf);
        atk |= b;
        if (occ & b) break;
    }
    return atk;
}

static inline U64 rook_attacks(int sq, U64 occ) {
    U64 atk = 0;
    int r = sq >> 3, f = sq & 7;
    for (int nr = r + 1; nr < 8; ++nr) {
        U64 b = 1ULL << (nr * 8 + f);
        atk |= b;
        if (occ & b) break;
    }
    for (int nr = r - 1; nr >= 0; --nr) {
        U64 b = 1ULL << (nr * 8 + f);
        atk |= b;
        if (occ & b) break;
    }
    for (int nf = f + 1; nf < 8; ++nf) {
        U64 b = 1ULL << (r * 8 + nf);
        atk |= b;
        if (occ & b) break;
    }
    for (int nf = f - 1; nf >= 0; --nf) {
        U64 b = 1ULL << (r * 8 + nf);
        atk |= b;
        if (occ & b) break;
    }
    return atk;
}

static const int CASTLE_MASK[64] = {
    13, 15, 15, 15, 12, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
     7, 15, 15, 15,  3, 15, 15, 11
};

struct Board {
    U64 bb[2][6] = {};
    U64 occ[2] = {};
    U64 occ_all = 0;
    int piece_on[64];
    int color_on[64];

    int side = WHITE;
    int castling = 0;
    int ep_sq = -1;
    int halfmove = 0;
    U64 hash = 0;

    U64 hash_history[1024];
    int hist_len = 0;

    Board() { clear(); }

    void clear() {
        std::memset(bb, 0, sizeof(bb));
        occ[0] = occ[1] = occ_all = 0;
        for (int i = 0; i < 64; ++i) {
            piece_on[i] = NO_PIECE;
            color_on[i] = -1;
        }
        side = WHITE;
        castling = 0;
        ep_sq = -1;
        halfmove = 0;
        hash = 0;
        hist_len = 0;
    }

    inline void put_piece(int c, int pt, int sq) {
        U64 b = 1ULL << sq;
        bb[c][pt] |= b;
        occ[c] |= b;
        occ_all |= b;
        piece_on[sq] = pt;
        color_on[sq] = c;
        hash ^= ZOB_PIECE[c][pt][sq];
    }

    inline void remove_piece(int c, int pt, int sq) {
        U64 b = 1ULL << sq;
        bb[c][pt] ^= b;
        occ[c] ^= b;
        occ_all ^= b;
        piece_on[sq] = NO_PIECE;
        color_on[sq] = -1;
        hash ^= ZOB_PIECE[c][pt][sq];
    }

    inline void move_piece(int c, int pt, int from, int to) {
        U64 fb = (1ULL << from) | (1ULL << to);
        bb[c][pt] ^= fb;
        occ[c] ^= fb;
        occ_all ^= fb;
        piece_on[from] = NO_PIECE;
        color_on[from] = -1;
        piece_on[to] = pt;
        color_on[to] = c;
        hash ^= ZOB_PIECE[c][pt][from] ^ ZOB_PIECE[c][pt][to];
    }

    bool set_fen(const std::string& fen) {
        clear();
        std::istringstream iss(fen);
        std::string placement, stm, cast, ep;
        int hm = 0, fm = 1;
        if (!(iss >> placement >> stm >> cast >> ep)) return false;
        if (iss >> hm) halfmove = hm;
        (void)fm;

        int r = 7, f = 0;
        for (char ch : placement) {
            if (ch == '/') {
                --r;
                f = 0;
            } else if (ch >= '1' && ch <= '8') {
                f += (ch - '0');
            } else {
                int c = (ch >= 'A' && ch <= 'Z') ? WHITE : BLACK;
                char lc = (c == WHITE) ? (ch - 'A' + 'a') : ch;
                int pt = NO_PIECE;
                if (lc == 'p') pt = PAWN;
                else if (lc == 'n') pt = KNIGHT;
                else if (lc == 'b') pt = BISHOP;
                else if (lc == 'r') pt = ROOK;
                else if (lc == 'q') pt = QUEEN;
                else if (lc == 'k') pt = KING;
                if (pt == NO_PIECE || r < 0 || f > 7) return false;
                put_piece(c, pt, r * 8 + f);
                ++f;
            }
        }

        side = (stm == "b") ? BLACK : WHITE;
        if (side == BLACK) hash ^= ZOB_SIDE;

        castling = 0;
        for (char ch : cast) {
            if (ch == 'K') castling |= 1;
            else if (ch == 'Q') castling |= 2;
            else if (ch == 'k') castling |= 4;
            else if (ch == 'q') castling |= 8;
        }
        hash ^= ZOB_CASTLE[castling];

        ep_sq = -1;
        if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h' && ep[1] >= '1' && ep[1] <= '8') {
            ep_sq = (ep[1] - '1') * 8 + (ep[0] - 'a');
            hash ^= ZOB_EP[ep_sq & 7];
        } else {
            hash ^= ZOB_EP[8];
        }

        hist_len = 0;
        hash_history[hist_len++] = hash;
        return true;
    }

    inline bool is_sq_attacked(int sq, int by_color) const {
        if (PAWN_ATK[by_color ^ 1][sq] & bb[by_color][PAWN]) return true;
        if (KNIGHT_ATK[sq] & bb[by_color][KNIGHT]) return true;
        if (KING_ATK[sq] & bb[by_color][KING]) return true;
        U64 bq = bb[by_color][BISHOP] | bb[by_color][QUEEN];
        if (bq && (bishop_attacks(sq, occ_all) & bq)) return true;
        U64 rq = bb[by_color][ROOK] | bb[by_color][QUEEN];
        if (rq && (rook_attacks(sq, occ_all) & rq)) return true;
        return false;
    }

    inline bool in_check(int c) const {
        if (!bb[c][KING]) return false;
        int ksq = ctz64(bb[c][KING]);
        return is_sq_attacked(ksq, c ^ 1);
    }

    inline bool make_move(Move m, Undo& u) {
        int us = side, them = us ^ 1;
        int from = m.from(), to = m.to(), fl = m.flag();

        u.captured = NO_PIECE;
        u.castling = castling;
        u.ep_sq = ep_sq;
        u.halfmove = halfmove;
        u.hash = hash;

        hash ^= ZOB_CASTLE[castling];
        hash ^= ZOB_EP[(ep_sq >= 0) ? (ep_sq & 7) : 8];

        int moved = piece_on[from];
        halfmove = (moved == PAWN || m.is_capture()) ? 0 : (halfmove + 1);
        ep_sq = -1;

        if (fl == MF_EP_CAPTURE) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            u.captured = PAWN;
            remove_piece(them, PAWN, cap_sq);
            move_piece(us, PAWN, from, to);
        } else {
            if (m.is_capture()) {
                u.captured = piece_on[to];
                remove_piece(them, u.captured, to);
            }
            if (m.is_promo()) {
                remove_piece(us, PAWN, from);
                put_piece(us, m.promo_piece(), to);
            } else {
                move_piece(us, moved, from, to);
                if (fl == MF_DOUBLE_PAWN) {
                    ep_sq = (us == WHITE) ? (from + 8) : (from - 8);
                } else if (fl == MF_KING_CASTLE) {
                    if (us == WHITE) move_piece(WHITE, ROOK, 7, 5);
                    else move_piece(BLACK, ROOK, 63, 61);
                } else if (fl == MF_QUEEN_CASTLE) {
                    if (us == WHITE) move_piece(WHITE, ROOK, 0, 3);
                    else move_piece(BLACK, ROOK, 56, 59);
                }
            }
        }

        castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        hash ^= ZOB_CASTLE[castling];
        hash ^= ZOB_EP[(ep_sq >= 0) ? (ep_sq & 7) : 8];
        side = them;
        hash ^= ZOB_SIDE;

        if (in_check(us)) {
            unmake_move(m, u);
            return false;
        }
        if (hist_len < 1024) hash_history[hist_len++] = hash;
        return true;
    }

    inline void unmake_move(Move m, const Undo& u) {
        if (hist_len > 0 && hash_history[hist_len - 1] == hash) --hist_len;
        side ^= 1;
        int us = side, them = us ^ 1;
        int from = m.from(), to = m.to(), fl = m.flag();

        if (fl == MF_EP_CAPTURE) {
            move_piece(us, PAWN, to, from);
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            put_piece(them, PAWN, cap_sq);
        } else {
            if (m.is_promo()) {
                remove_piece(us, m.promo_piece(), to);
                put_piece(us, PAWN, from);
            } else {
                int moved = piece_on[to];
                move_piece(us, moved, to, from);
                if (fl == MF_KING_CASTLE) {
                    if (us == WHITE) move_piece(WHITE, ROOK, 5, 7);
                    else move_piece(BLACK, ROOK, 61, 63);
                } else if (fl == MF_QUEEN_CASTLE) {
                    if (us == WHITE) move_piece(WHITE, ROOK, 3, 0);
                    else move_piece(BLACK, ROOK, 59, 56);
                }
            }
            if (u.captured != NO_PIECE) {
                put_piece(them, u.captured, to);
            }
        }

        castling = u.castling;
        ep_sq = u.ep_sq;
        halfmove = u.halfmove;
        hash = u.hash;
    }

    inline void make_null(Undo& u) {
        u.ep_sq = ep_sq;
        u.halfmove = halfmove;
        u.hash = hash;
        hash ^= ZOB_EP[(ep_sq >= 0) ? (ep_sq & 7) : 8];
        ep_sq = -1;
        hash ^= ZOB_EP[8];
        side ^= 1;
        hash ^= ZOB_SIDE;
        if (hist_len < 1024) hash_history[hist_len++] = hash;
    }

    inline void unmake_null(const Undo& u) {
        if (hist_len > 0) --hist_len;
        side ^= 1;
        ep_sq = u.ep_sq;
        halfmove = u.halfmove;
        hash = u.hash;
    }

    inline bool is_repetition() const {
        int start = std::max(0, hist_len - 1 - halfmove);
        for (int i = hist_len - 3; i >= start; i -= 2) {
            if (hash_history[i] == hash) return true;
        }
        return false;
    }

    inline bool is_insufficient_material() const {
        if (bb[0][PAWN] | bb[1][PAWN] | bb[0][ROOK] | bb[1][ROOK] | bb[0][QUEEN] | bb[1][QUEEN]) return false;
        int minors = popcount64(bb[0][KNIGHT] | bb[1][KNIGHT] | bb[0][BISHOP] | bb[1][BISHOP]);
        return minors <= 1;
    }

    inline bool has_non_pawn_material(int c) const {
        return (bb[c][KNIGHT] | bb[c][BISHOP] | bb[c][ROOK] | bb[c][QUEEN]) != 0;
    }

    void gen_pseudo_moves(MoveList& list, bool captures_only = false) const {
        list.count = 0;
        int us = side, them = us ^ 1;
        U64 us_occ = occ[us], them_occ = occ[them];

        U64 pawns = bb[us][PAWN];
        if (us == WHITE) {
            if (!captures_only) {
                U64 single = (pawns << 8) & ~occ_all;
                U64 promo = single & 0xFF00000000000000ULL;
                U64 quiet = single & ~0xFF00000000000000ULL;
                U64 dbl = ((quiet & 0x0000000000FF0000ULL) << 8) & ~occ_all;
                while (quiet) { int to = pop_lsb(quiet); list.push(Move(to - 8, to, MF_QUIET)); }
                while (dbl) { int to = pop_lsb(dbl); list.push(Move(to - 16, to, MF_DOUBLE_PAWN)); }
                while (promo) {
                    int to = pop_lsb(promo);
                    list.push(Move(to - 8, to, MF_PROMO_Q));
                    list.push(Move(to - 8, to, MF_PROMO_R));
                    list.push(Move(to - 8, to, MF_PROMO_B));
                    list.push(Move(to - 8, to, MF_PROMO_N));
                }
            } else {
                U64 promo = ((pawns << 8) & ~occ_all) & 0xFF00000000000000ULL;
                while (promo) { int to = pop_lsb(promo); list.push(Move(to - 8, to, MF_PROMO_Q)); }
            }
            U64 cap_l = ((pawns & ~FILE_MASK[0]) << 7) & them_occ;
            U64 cap_r = ((pawns & ~FILE_MASK[7]) << 9) & them_occ;
            while (cap_l) {
                int to = pop_lsb(cap_l);
                if (to >= 56) {
                    list.push(Move(to - 7, to, MF_PROMO_CAP_Q));
                    if (!captures_only) {
                        list.push(Move(to - 7, to, MF_PROMO_CAP_R));
                        list.push(Move(to - 7, to, MF_PROMO_CAP_B));
                        list.push(Move(to - 7, to, MF_PROMO_CAP_N));
                    }
                } else list.push(Move(to - 7, to, MF_CAPTURE));
            }
            while (cap_r) {
                int to = pop_lsb(cap_r);
                if (to >= 56) {
                    list.push(Move(to - 9, to, MF_PROMO_CAP_Q));
                    if (!captures_only) {
                        list.push(Move(to - 9, to, MF_PROMO_CAP_R));
                        list.push(Move(to - 9, to, MF_PROMO_CAP_B));
                        list.push(Move(to - 9, to, MF_PROMO_CAP_N));
                    }
                } else list.push(Move(to - 9, to, MF_CAPTURE));
            }
            if (ep_sq >= 0) {
                U64 ep_from = PAWN_ATK[BLACK][ep_sq] & pawns;
                while (ep_from) { int from = pop_lsb(ep_from); list.push(Move(from, ep_sq, MF_EP_CAPTURE)); }
            }
        } else {
            if (!captures_only) {
                U64 single = (pawns >> 8) & ~occ_all;
                U64 promo = single & 0x00000000000000FFULL;
                U64 quiet = single & ~0x00000000000000FFULL;
                U64 dbl = ((quiet & 0x0000FF0000000000ULL) >> 8) & ~occ_all;
                while (quiet) { int to = pop_lsb(quiet); list.push(Move(to + 8, to, MF_QUIET)); }
                while (dbl) { int to = pop_lsb(dbl); list.push(Move(to + 16, to, MF_DOUBLE_PAWN)); }
                while (promo) {
                    int to = pop_lsb(promo);
                    list.push(Move(to + 8, to, MF_PROMO_Q));
                    list.push(Move(to + 8, to, MF_PROMO_R));
                    list.push(Move(to + 8, to, MF_PROMO_B));
                    list.push(Move(to + 8, to, MF_PROMO_N));
                }
            } else {
                U64 promo = ((pawns >> 8) & ~occ_all) & 0x00000000000000FFULL;
                while (promo) { int to = pop_lsb(promo); list.push(Move(to + 8, to, MF_PROMO_Q)); }
            }
            U64 cap_l = ((pawns & ~FILE_MASK[7]) >> 7) & them_occ;
            U64 cap_r = ((pawns & ~FILE_MASK[0]) >> 9) & them_occ;
            while (cap_l) {
                int to = pop_lsb(cap_l);
                if (to <= 7) {
                    list.push(Move(to + 7, to, MF_PROMO_CAP_Q));
                    if (!captures_only) {
                        list.push(Move(to + 7, to, MF_PROMO_CAP_R));
                        list.push(Move(to + 7, to, MF_PROMO_CAP_B));
                        list.push(Move(to + 7, to, MF_PROMO_CAP_N));
                    }
                } else list.push(Move(to + 7, to, MF_CAPTURE));
            }
            while (cap_r) {
                int to = pop_lsb(cap_r);
                if (to <= 7) {
                    list.push(Move(to + 9, to, MF_PROMO_CAP_Q));
                    if (!captures_only) {
                        list.push(Move(to + 9, to, MF_PROMO_CAP_R));
                        list.push(Move(to + 9, to, MF_PROMO_CAP_B));
                        list.push(Move(to + 9, to, MF_PROMO_CAP_N));
                    }
                } else list.push(Move(to + 9, to, MF_CAPTURE));
            }
            if (ep_sq >= 0) {
                U64 ep_from = PAWN_ATK[WHITE][ep_sq] & pawns;
                while (ep_from) { int from = pop_lsb(ep_from); list.push(Move(from, ep_sq, MF_EP_CAPTURE)); }
            }
        }

        U64 target_mask = captures_only ? them_occ : ~us_occ;

        U64 b = bb[us][KNIGHT];
        while (b) {
            int from = pop_lsb(b);
            U64 atk = KNIGHT_ATK[from] & target_mask;
            while (atk) {
                int to = pop_lsb(atk);
                list.push(Move(from, to, (them_occ & (1ULL << to)) ? MF_CAPTURE : MF_QUIET));
            }
        }

        b = bb[us][BISHOP];
        while (b) {
            int from = pop_lsb(b);
            U64 atk = bishop_attacks(from, occ_all) & target_mask;
            while (atk) {
                int to = pop_lsb(atk);
                list.push(Move(from, to, (them_occ & (1ULL << to)) ? MF_CAPTURE : MF_QUIET));
            }
        }

        b = bb[us][ROOK];
        while (b) {
            int from = pop_lsb(b);
            U64 atk = rook_attacks(from, occ_all) & target_mask;
            while (atk) {
                int to = pop_lsb(atk);
                list.push(Move(from, to, (them_occ & (1ULL << to)) ? MF_CAPTURE : MF_QUIET));
            }
        }

        b = bb[us][QUEEN];
        while (b) {
            int from = pop_lsb(b);
            U64 atk = (bishop_attacks(from, occ_all) | rook_attacks(from, occ_all)) & target_mask;
            while (atk) {
                int to = pop_lsb(atk);
                list.push(Move(from, to, (them_occ & (1ULL << to)) ? MF_CAPTURE : MF_QUIET));
            }
        }

        if (bb[us][KING]) {
            int from = ctz64(bb[us][KING]);
            U64 atk = KING_ATK[from] & target_mask;
            while (atk) {
                int to = pop_lsb(atk);
                list.push(Move(from, to, (them_occ & (1ULL << to)) ? MF_CAPTURE : MF_QUIET));
            }
            if (!captures_only) {
                if (us == WHITE) {
                    if ((castling & 1) && !(occ_all & 0x60ULL) &&
                        !is_sq_attacked(4, BLACK) && !is_sq_attacked(5, BLACK) && !is_sq_attacked(6, BLACK)) {
                        list.push(Move(4, 6, MF_KING_CASTLE));
                    }
                    if ((castling & 2) && !(occ_all & 0x0EULL) &&
                        !is_sq_attacked(4, BLACK) && !is_sq_attacked(3, BLACK) && !is_sq_attacked(2, BLACK)) {
                        list.push(Move(4, 2, MF_QUEEN_CASTLE));
                    }
                } else {
                    if ((castling & 4) && !(occ_all & (0x60ULL << 56)) &&
                        !is_sq_attacked(60, WHITE) && !is_sq_attacked(61, WHITE) && !is_sq_attacked(62, WHITE)) {
                        list.push(Move(60, 62, MF_KING_CASTLE));
                    }
                    if ((castling & 8) && !(occ_all & (0x0EULL << 56)) &&
                        !is_sq_attacked(60, WHITE) && !is_sq_attacked(59, WHITE) && !is_sq_attacked(58, WHITE)) {
                        list.push(Move(60, 58, MF_QUEEN_CASTLE));
                    }
                }
            }
        }
    }

    bool push_uci(const std::string& uci) {
        if (uci.size() < 4) return false;
        int from = (uci[1] - '1') * 8 + (uci[0] - 'a');
        int to = (uci[3] - '1') * 8 + (uci[2] - 'a');
        int promo = NO_PIECE;
        if (uci.size() >= 5) {
            char pc = uci[4];
            if (pc == 'q' || pc == 'Q') promo = QUEEN;
            else if (pc == 'r' || pc == 'R') promo = ROOK;
            else if (pc == 'b' || pc == 'B') promo = BISHOP;
            else if (pc == 'n' || pc == 'N') promo = KNIGHT;
        }
        MoveList ml;
        gen_pseudo_moves(ml, false);
        for (int i = 0; i < ml.count; ++i) {
            Move m = ml.moves[i];
            if (m.from() == from && m.to() == to) {
                if (m.is_promo() && m.promo_piece() != promo) continue;
                Undo u;
                if (make_move(m, u)) return true;
            }
        }
        return false;
    }
};

static std::string move_to_uci(Move m) {
    if (m.empty()) return "0000";
    char buf[6];
    buf[0] = static_cast<char>('a' + (m.from() & 7));
    buf[1] = static_cast<char>('1' + (m.from() >> 3));
    buf[2] = static_cast<char>('a' + (m.to() & 7));
    buf[3] = static_cast<char>('1' + (m.to() >> 3));
    int len = 4;
    if (m.is_promo()) {
        static const char pc[6] = {'p', 'n', 'b', 'r', 'q', 'k'};
        buf[4] = pc[m.promo_piece()];
        len = 5;
    }
    buf[len] = '\0';
    return std::string(buf);
}

static U64 perft_rec(Board& b, int depth) {
    if (depth == 0) return 1;
    MoveList ml;
    b.gen_pseudo_moves(ml, false);
    U64 nodes = 0;
    for (int i = 0; i < ml.count; ++i) {
        Undo u;
        if (b.make_move(ml.moves[i], u)) {
            nodes += (depth == 1) ? 1 : perft_rec(b, depth - 1);
            b.unmake_move(ml.moves[i], u);
        }
    }
    return nodes;
}

static inline int center_manhattan(int sq) {
    int f = sq & 7, r = sq >> 3;
    int df = std::max({3 - f, f - 4, 0});
    int dr = std::max({3 - r, r - 4, 0});
    return df + dr;
}

static inline int chebyshev(int sq1, int sq2) {
    return std::max(std::abs((sq1 & 7) - (sq2 & 7)), std::abs((sq1 >> 3) - (sq2 >> 3)));
}

static int evaluate(const Board& b) {
    int mg[2] = {0, 0};
    int eg[2] = {0, 0};
    int phase = 0;

    for (int c = 0; c < 2; ++c) {
        for (int pt = 0; pt < 6; ++pt) {
            U64 x = b.bb[c][pt];
            int inc = PHASE_INC[pt];
            while (x) {
                int sq = pop_lsb(x);
                mg[c] += MG_TABLE[c][pt][sq];
                eg[c] += EG_TABLE[c][pt][sq];
                phase += inc;
            }
        }
        if (popcount64(b.bb[c][BISHOP]) >= 2) {
            mg[c] += 30;
            eg[c] += 40;
        }
        U64 p = b.bb[c][PAWN];
        U64 opp_p = b.bb[c ^ 1][PAWN];
        while (p) {
            int sq = pop_lsb(p);
            if (!(PASSED_MASK[c][sq] & opp_p)) {
                int r = (c == WHITE) ? (sq >> 3) : (7 - (sq >> 3));
                mg[c] += PASSED_BONUS_EG[r] >> 1;
                eg[c] += PASSED_BONUS_EG[r];
            }
        }
        U64 rks = b.bb[c][ROOK];
        while (rks) {
            int sq = pop_lsb(rks);
            U64 fm = FILE_MASK[sq & 7];
            if (!(b.bb[c][PAWN] & fm)) {
                int bonus = !(opp_p & fm) ? 22 : 10;
                mg[c] += bonus;
                eg[c] += bonus >> 1;
            }
        }
    }

    int mg_phase = std::min(phase, 24);
    int eg_phase = 24 - mg_phase;
    int score = ((mg[WHITE] - mg[BLACK]) * mg_phase + (eg[WHITE] - eg[BLACK]) * eg_phase) / 24;

    if (eg_phase >= 14 && std::abs(score) >= 350 && b.bb[WHITE][KING] && b.bb[BLACK][KING]) {
        int wk = ctz64(b.bb[WHITE][KING]);
        int bk = ctz64(b.bb[BLACK][KING]);
        if (score > 0) {
            score += center_manhattan(bk) * 14 + (8 - chebyshev(wk, bk)) * 8;
        } else {
            score -= center_manhattan(wk) * 14 + (8 - chebyshev(wk, bk)) * 8;
        }
    }

    int res = (b.side == WHITE) ? score : -score;
    return res + 10;
}

constexpr int TT_BITS = 20;
constexpr size_t TT_SIZE = 1ULL << TT_BITS;
constexpr size_t TT_MASK = TT_SIZE - 1;

enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

struct TTEntry {
    U64 key = 0;
    int32_t score = 0;
    uint16_t best_move = 0;
    int8_t depth = -1;
    uint8_t flag = TT_NONE;
    uint8_t gen = 0;
};

static TTEntry TT[TT_SIZE];
static uint8_t TT_GEN = 0;

constexpr int INF_SCORE = 120000;
constexpr int MATE_SCORE = 100000;
constexpr int MATE_THRESH = 99000;
constexpr int MAX_PLY = 64;

struct Searcher {
    std::chrono::steady_clock::time_point start_tp;
    int time_limit_ms = 380;
    uint64_t nodes = 0;
    bool stop = false;
    bool allow_timeout = false;

    Move killers[MAX_PLY][2];
    int history[2][64][64];

    void reset(int time_ms) {
        start_tp = std::chrono::steady_clock::now();
        time_limit_ms = std::max(1, time_ms);
        nodes = 0;
        stop = false;
        allow_timeout = false;
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        ++TT_GEN;
    }

    inline void check_time() {
        ++nodes;
        if (allow_timeout && (nodes & 2047) == 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start_tp)
                               .count();
            if (elapsed >= time_limit_ms) stop = true;
        }
    }

    inline int score_move(const Board& b, Move m, int ply, Move tt_move) const {
        if (m == tt_move) return 2000000;
        if (m.flag() == MF_PROMO_Q || m.flag() == MF_PROMO_CAP_Q) return 1500000;
        if (m.is_capture()) {
            int victim = (m.flag() == MF_EP_CAPTURE) ? PAWN : b.piece_on[m.to()];
            int attacker = b.piece_on[m.from()];
            return 1000000 + 10 * MAT_SIMPLE[victim] - MAT_SIMPLE[attacker];
        }
        if (ply < MAX_PLY) {
            if (m == killers[ply][0]) return 900000;
            if (m == killers[ply][1]) return 800000;
        }
        return history[b.side][m.from()][m.to()];
    }

    int quiesce(Board& b, int alpha, int beta, int q_ply) {
        check_time();
        if (stop) return 0;

        int stand_pat = evaluate(b);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
        if (q_ply <= 0) return alpha;

        MoveList ml;
        b.gen_pseudo_moves(ml, true);
        if (ml.count == 0) return alpha;

        int scores[256];
        for (int i = 0; i < ml.count; ++i) scores[i] = score_move(b, ml.moves[i], MAX_PLY, Move());

        for (int i = 0; i < ml.count; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < ml.count; ++j) {
                if (scores[j] > scores[best_idx]) best_idx = j;
            }
            std::swap(ml.moves[i], ml.moves[best_idx]);
            std::swap(scores[i], scores[best_idx]);

            Move m = ml.moves[i];
            if (!m.is_promo()) {
                int victim = (m.flag() == MF_EP_CAPTURE) ? PAWN : b.piece_on[m.to()];
                if (stand_pat + MAT_SIMPLE[victim] + 180 < alpha) continue;
            }

            Undo u;
            if (!b.make_move(m, u)) continue;
            int sc = -quiesce(b, -beta, -alpha, q_ply - 1);
            b.unmake_move(m, u);

            if (stop) return 0;
            if (sc >= beta) return beta;
            if (sc > alpha) alpha = sc;
        }
        return alpha;
    }

    int negamax(Board& b, int depth, int alpha, int beta, int ply, bool allow_null) {
        check_time();
        if (stop) return 0;
        if (ply >= MAX_PLY - 1) return evaluate(b);

        if (ply > 0) {
            if (b.halfmove >= 100 || b.is_repetition() || b.is_insufficient_material()) return 0;
        }

        bool in_chk = b.in_check(b.side);
        if (in_chk && ply < 24) ++depth;
        if (depth <= 0) return quiesce(b, alpha, beta, 8);

        int alpha_orig = alpha;
        bool is_pv = (beta - alpha > 1);

        TTEntry& tte = TT[b.hash & TT_MASK];
        Move tt_move;
        if (tte.key == b.hash && tte.flag != TT_NONE) {
            tt_move.data = tte.best_move;
            if (tte.depth >= depth && !is_pv && ply > 0) {
                int tts = tte.score;
                if (tts > MATE_THRESH) tts -= ply;
                else if (tts < -MATE_THRESH) tts += ply;
                if (tte.flag == TT_EXACT) return tts;
                if (tte.flag == TT_LOWER && tts > alpha) alpha = tts;
                else if (tte.flag == TT_UPPER && tts < beta) beta = tts;
                if (alpha >= beta) return tts;
            }
        }

        int static_eval = in_chk ? -INF_SCORE : evaluate(b);
        if (!is_pv && !in_chk && depth <= 2 && std::abs(beta) < MATE_THRESH) {
            if (static_eval - 120 * depth >= beta) return static_eval;
        }

        if (allow_null && !is_pv && !in_chk && depth >= 3 && ply > 0 &&
            static_eval >= beta && b.has_non_pawn_material(b.side)) {
            int R = (depth >= 6) ? 3 : 2;
            Undo nu;
            b.make_null(nu);
            int null_sc = -negamax(b, depth - 1 - R, -beta, -beta + 1, ply + 1, false);
            b.unmake_null(nu);
            if (stop) return 0;
            if (null_sc >= beta) return beta;
        }

        MoveList ml;
        b.gen_pseudo_moves(ml, false);
        int scores[256];
        for (int i = 0; i < ml.count; ++i) scores[i] = score_move(b, ml.moves[i], ply, tt_move);

        int legal_count = 0;
        int best_score = -INF_SCORE;
        Move best_move;

        for (int i = 0; i < ml.count; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < ml.count; ++j) {
                if (scores[j] > scores[best_idx]) best_idx = j;
            }
            std::swap(ml.moves[i], ml.moves[best_idx]);
            std::swap(scores[i], scores[best_idx]);

            Move m = ml.moves[i];
            Undo u;
            if (!b.make_move(m, u)) continue;
            ++legal_count;

            bool gives_chk = b.in_check(b.side);
            bool is_quiet = !m.is_capture() && !m.is_promo();

            int sc;
            if (legal_count == 1) {
                sc = -negamax(b, depth - 1, -beta, -alpha, ply + 1, true);
            } else {
                int reduction = 0;
                if (depth >= 3 && legal_count >= 4 && is_quiet && !in_chk && !gives_chk) {
                    reduction = (legal_count >= 10 && depth >= 5) ? 2 : 1;
                }
                sc = -negamax(b, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, true);
                if (sc > alpha && reduction > 0) {
                    sc = -negamax(b, depth - 1, -alpha - 1, -alpha, ply + 1, true);
                }
                if (sc > alpha && sc < beta) {
                    sc = -negamax(b, depth - 1, -beta, -alpha, ply + 1, true);
                }
            }
            b.unmake_move(m, u);

            if (stop) return 0;

            if (sc > best_score) {
                best_score = sc;
                best_move = m;
            }
            if (sc > alpha) {
                alpha = sc;
            }
            if (alpha >= beta) {
                if (is_quiet && ply < MAX_PLY) {
                    if (killers[ply][0] != m) {
                        killers[ply][1] = killers[ply][0];
                        killers[ply][0] = m;
                    }
                    int& h = history[b.side][m.from()][m.to()];
                    h = std::min(h + depth * depth, 500000);
                }
                break;
            }
        }

        if (legal_count == 0) {
            return in_chk ? (-MATE_SCORE + ply) : 0;
        }

        if (tte.key != b.hash || depth >= tte.depth || tte.gen != TT_GEN) {
            int store_sc = best_score;
            if (store_sc > MATE_THRESH) store_sc += ply;
            else if (store_sc < -MATE_THRESH) store_sc -= ply;
            tte.key = b.hash;
            tte.score = store_sc;
            tte.best_move = best_move.data;
            tte.depth = static_cast<int8_t>(depth);
            tte.flag = (best_score <= alpha_orig) ? TT_UPPER : ((best_score >= beta) ? TT_LOWER : TT_EXACT);
            tte.gen = TT_GEN;
        }

        return best_score;
    }
};

static Searcher G_SEARCHER;

static std::unordered_map<std::string, double> parse_policy_csv(const char* csv) {
    std::unordered_map<std::string, double> mp;
    if (!csv || !csv[0]) return mp;
    std::string s(csv);
    size_t start = 0;
    while (start < s.size()) {
        size_t comma = s.find(',', start);
        if (comma == std::string::npos) comma = s.size();
        size_t colon = s.find(':', start);
        if (colon != std::string::npos && colon < comma) {
            std::string uci = s.substr(start, colon - start);
            double prob = std::atof(s.substr(colon + 1, comma - colon - 1).c_str());
            mp[uci] = prob;
        }
        start = comma + 1;
    }
    return mp;
}

}  // namespace chess_core

EXPORT_API uint64_t perft_fen(const char* fen, int depth) {
    chess_core::init_tables();
    chess_core::Board b;
    if (!fen || !b.set_fen(fen)) return 0;
    return chess_core::perft_rec(b, depth);
}

EXPORT_API int search_best_move(
    const char* root_fen,
    const char* history_uci,
    const char* policy_csv,
    int max_depth,
    int time_ms,
    int policy_weight_cp,
    char* out_uci,
    int* out_score_cp,
    int* out_depth_reached,
    uint64_t* out_nodes
) {
    using namespace chess_core;
    init_tables();

    if (!root_fen || !out_uci) return -1;
    std::strcpy(out_uci, "0000");
    if (out_score_cp) *out_score_cp = 0;
    if (out_depth_reached) *out_depth_reached = 0;
    if (out_nodes) *out_nodes = 0;

    Board b;
    if (!b.set_fen(root_fen)) return -2;

    if (history_uci && history_uci[0]) {
        std::istringstream iss(history_uci);
        std::string mv_str;
        while (iss >> mv_str) {
            if (!b.push_uci(mv_str)) return -3;
        }
    }

    MoveList pseudo;
    b.gen_pseudo_moves(pseudo, false);
    std::vector<Move> root_moves;
    root_moves.reserve(pseudo.count);

    auto policy_map = parse_policy_csv(policy_csv);

    for (int i = 0; i < pseudo.count; ++i) {
        Undo u;
        if (b.make_move(pseudo.moves[i], u)) {
            MoveList opp_ml;
            b.gen_pseudo_moves(opp_ml, false);
            bool opp_has_legal = false;
            for (int j = 0; j < opp_ml.count; ++j) {
                Undo u2;
                if (b.make_move(opp_ml.moves[j], u2)) {
                    b.unmake_move(opp_ml.moves[j], u2);
                    opp_has_legal = true;
                    break;
                }
            }
            bool is_mate = !opp_has_legal && b.in_check(b.side);
            b.unmake_move(pseudo.moves[i], u);
            if (is_mate) {
                std::string uci = move_to_uci(pseudo.moves[i]);
                std::strcpy(out_uci, uci.c_str());
                if (out_score_cp) *out_score_cp = MATE_SCORE - 1;
                if (out_depth_reached) *out_depth_reached = 1;
                if (out_nodes) *out_nodes = static_cast<uint64_t>(i + 1);
                return 0;
            }
            root_moves.push_back(pseudo.moves[i]);
        }
    }

    if (root_moves.empty()) return -4;
    if (root_moves.size() == 1) {
        std::string uci = move_to_uci(root_moves[0]);
        std::strcpy(out_uci, uci.c_str());
        if (out_depth_reached) *out_depth_reached = 1;
        if (out_nodes) *out_nodes = 1;
        return 0;
    }

    auto get_prob = [&](Move m) -> double {
        auto it = policy_map.find(move_to_uci(m));
        return (it != policy_map.end()) ? it->second : 0.0;
    };

    auto get_bonus = [&](Move m) -> int {
        if (policy_weight_cp <= 0) return 0;
        return static_cast<int>(get_prob(m) * policy_weight_cp);
    };

    std::stable_sort(root_moves.begin(), root_moves.end(), [&](Move a, Move b_mv) {
        double sa = get_prob(a) * 1000.0 + (a.is_capture() ? 50.0 : 0.0) + (a.is_promo() ? 80.0 : 0.0);
        double sb = get_prob(b_mv) * 1000.0 + (b_mv.is_capture() ? 50.0 : 0.0) + (b_mv.is_promo() ? 80.0 : 0.0);
        return sa > sb;
    });

    G_SEARCHER.reset(time_ms);
    max_depth = std::clamp(max_depth, 1, 20);

    Move completed_best = root_moves[0];
    int completed_score = 0;
    int completed_depth = 0;

    for (int depth = 1; depth <= max_depth; ++depth) {
        G_SEARCHER.allow_timeout = (depth >= 2);

        int alpha = -INF_SCORE;
        int beta = INF_SCORE;
        if (depth >= 4 && std::abs(completed_score) < MATE_THRESH) {
            alpha = completed_score - 60;
            beta = completed_score + 60;
        }

        Move iter_best = root_moves[0];
        int iter_best_adj = -INF_SCORE;
        int iter_best_raw = -INF_SCORE;

        bool iter_completed = false;
        for (int attempt = 0; attempt < 2; ++attempt) {
            iter_best = root_moves[0];
            iter_best_adj = -INF_SCORE;
            iter_best_raw = -INF_SCORE;

                int a = alpha;
            for (size_t i = 0; i < root_moves.size(); ++i) {
                Move m = root_moves[i];
                int bonus = get_bonus(m);
                Undo u;
                b.make_move(m, u);

                int raw_sc;
                bool is_exact_beat = false;

                if (i == 0) {
                    int w_alpha = (std::abs(a) < MATE_THRESH) ? (a - bonus) : a;
                    int w_beta = (std::abs(beta) < MATE_THRESH) ? (beta - bonus) : beta;
                    if (w_alpha >= w_beta) w_alpha = w_beta - 1;
                    raw_sc = -G_SEARCHER.negamax(b, depth - 1, -w_beta, -w_alpha, 1, true);
                    is_exact_beat = true;
                } else {
                        int thresh = (std::abs(a) < MATE_THRESH) ? (a - bonus) : a;
                    raw_sc = -G_SEARCHER.negamax(b, depth - 1, -thresh - 1, -thresh, 1, true);
                    if (!G_SEARCHER.stop && raw_sc > thresh) {
                        int w_beta = (std::abs(beta) < MATE_THRESH) ? (beta - bonus) : beta;
                        if (raw_sc < w_beta) {
                            raw_sc = -G_SEARCHER.negamax(b, depth - 1, -w_beta, -thresh, 1, true);
                        }
                        if (!G_SEARCHER.stop && raw_sc > thresh) {
                            is_exact_beat = true;
                        }
                    }
                }
                b.unmake_move(m, u);

                if (G_SEARCHER.stop) break;

                if (is_exact_beat) {
                    int adj_sc = (std::abs(raw_sc) < MATE_THRESH) ? (raw_sc + bonus) : raw_sc;
                    if (adj_sc > iter_best_adj) {
                        iter_best_adj = adj_sc;
                        iter_best_raw = raw_sc;
                        iter_best = m;
                    }
                    if (adj_sc > a) a = adj_sc;
                }
            }

            if (G_SEARCHER.stop) break;
            if (attempt == 0 && (iter_best_adj <= alpha || iter_best_adj >= beta)) {
                alpha = -INF_SCORE;
                beta = INF_SCORE;
                continue;
            }
            iter_completed = true;
            break;
        }

        if (!iter_completed || G_SEARCHER.stop) break;

        completed_best = iter_best;
        completed_score = iter_best_raw;
        completed_depth = depth;

        auto it = std::find(root_moves.begin(), root_moves.end(), completed_best);
        if (it != root_moves.end() && it != root_moves.begin()) {
            std::rotate(root_moves.begin(), it, it + 1);
        }

        if (std::abs(completed_score) >= MATE_THRESH) break;

        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - G_SEARCHER.start_tp)
                           .count();
        if (elapsed * 100 >= G_SEARCHER.time_limit_ms * 75) break;
    }

    std::string best_uci = move_to_uci(completed_best);
    std::strcpy(out_uci, best_uci.c_str());
    if (out_score_cp) *out_score_cp = completed_score;
    if (out_depth_reached) *out_depth_reached = completed_depth;
    if (out_nodes) *out_nodes = G_SEARCHER.nodes;
    return 0;
}

EXPORT_API int score_root_moves(
    const char* root_fen,
    const char* history_uci,
    int max_depth,
    int time_ms,
    int blunder_margin_cp,
    char* out_scores_buf,
    int buf_size,
    int* out_depth_reached,
    uint64_t* out_nodes
) {
    using namespace chess_core;
    init_tables();

    if (!root_fen || !out_scores_buf || buf_size < 16) return -1;
    out_scores_buf[0] = '\0';
    if (out_depth_reached) *out_depth_reached = 0;
    if (out_nodes) *out_nodes = 0;

    Board b;
    if (!b.set_fen(root_fen)) return -2;

    if (history_uci && history_uci[0]) {
        std::istringstream iss(history_uci);
        std::string mv_str;
        while (iss >> mv_str) {
            if (!b.push_uci(mv_str)) return -3;
        }
    }

    MoveList pseudo;
    b.gen_pseudo_moves(pseudo, false);
    std::vector<Move> root_moves;
    root_moves.reserve(pseudo.count);

    for (int i = 0; i < pseudo.count; ++i) {
        Undo u;
        if (b.make_move(pseudo.moves[i], u)) {
            MoveList opp_ml;
            b.gen_pseudo_moves(opp_ml, false);
            bool opp_has_legal = false;
            for (int j = 0; j < opp_ml.count; ++j) {
                Undo u2;
                if (b.make_move(opp_ml.moves[j], u2)) {
                    b.unmake_move(opp_ml.moves[j], u2);
                    opp_has_legal = true;
                    break;
                }
            }
            bool is_mate = !opp_has_legal && b.in_check(b.side);
            b.unmake_move(pseudo.moves[i], u);
            if (is_mate) {
                std::string res = move_to_uci(pseudo.moves[i]) + ":" + std::to_string(MATE_SCORE - 1);
                if (static_cast<int>(res.size()) < buf_size) {
                    std::strcpy(out_scores_buf, res.c_str());
                }
                if (out_depth_reached) *out_depth_reached = 1;
                if (out_nodes) *out_nodes = static_cast<uint64_t>(i + 1);
                return 0;
            }
            root_moves.push_back(pseudo.moves[i]);
        }
    }

    if (root_moves.empty()) return -4;
    if (root_moves.size() == 1) {
        std::string res = move_to_uci(root_moves[0]) + ":0";
        if (static_cast<int>(res.size()) < buf_size) {
            std::strcpy(out_scores_buf, res.c_str());
        }
        if (out_depth_reached) *out_depth_reached = 1;
        if (out_nodes) *out_nodes = 1;
        return 0;
    }

    G_SEARCHER.reset(time_ms);
    max_depth = std::clamp(max_depth, 1, 8);
    int margin = std::max(0, blunder_margin_cp);

    std::vector<std::pair<Move, int>> completed_scores;
    completed_scores.reserve(root_moves.size());
    for (Move m : root_moves) completed_scores.push_back({m, 0});
    int completed_depth = 0;

    for (int depth = 1; depth <= max_depth; ++depth) {
        G_SEARCHER.allow_timeout = (depth >= 2);
        std::vector<std::pair<Move, int>> iter_scores;
        iter_scores.reserve(root_moves.size());
        int best_sc = -INF_SCORE;

        for (size_t i = 0; i < root_moves.size(); ++i) {
            Move m = root_moves[i];
            Undo u;
            b.make_move(m, u);

            int sc;
            if (i == 0 || margin >= 5000) {
                sc = -G_SEARCHER.negamax(b, depth - 1, -INF_SCORE, INF_SCORE, 1, true);
            } else {
                int cutoff = (best_sc > -MATE_THRESH) ? (best_sc - margin - 15) : -INF_SCORE;
                sc = -G_SEARCHER.negamax(b, depth - 1, -INF_SCORE, -cutoff + 1, 1, true);
                if (!G_SEARCHER.stop && sc < cutoff) {
                    sc = cutoff - 1;
                }
            }
            b.unmake_move(m, u);
            if (G_SEARCHER.stop) break;

            if (sc > best_sc) best_sc = sc;
            iter_scores.push_back({m, sc});
        }

        if (G_SEARCHER.stop || iter_scores.size() != root_moves.size()) break;

        std::stable_sort(iter_scores.begin(), iter_scores.end(), [](const auto& a, const auto& b_it) {
            return a.second > b_it.second;
        });
        completed_scores = iter_scores;
        completed_depth = depth;
        root_moves.clear();
        for (const auto& kv : completed_scores) root_moves.push_back(kv.first);

        if (std::abs(completed_scores[0].second) >= MATE_THRESH) break;
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - G_SEARCHER.start_tp)
                           .count();
        if (elapsed * 100 >= G_SEARCHER.time_limit_ms * 75) break;
    }

    std::ostringstream oss;
    for (size_t i = 0; i < completed_scores.size(); ++i) {
        if (i > 0) oss << ',';
        oss << move_to_uci(completed_scores[i].first) << ':' << completed_scores[i].second;
    }
    std::string out_str = oss.str();
    if (static_cast<int>(out_str.size()) >= buf_size) {
        out_str.resize(buf_size - 1);
        size_t last_comma = out_str.rfind(',');
        if (last_comma != std::string::npos) out_str.resize(last_comma);
    }
    std::strcpy(out_scores_buf, out_str.c_str());
    if (out_depth_reached) *out_depth_reached = completed_depth;
    if (out_nodes) *out_nodes = G_SEARCHER.nodes;
    return 0;
}
