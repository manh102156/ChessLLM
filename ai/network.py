import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# Lớp cơ chế Tự chú ý Nhân quả Đa đầu (Causal Multi-Head Self-Attention) trong kiến trúc Decoder-only
class CausalSelfAttention(nn.Module):
    # Khởi tạo các tầng chiếu tuyến tính Query-Key-Value (QKV), tầng chiếu đầu ra và Dropout chống quá khớp
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim
        self.dropout = dropout

        # Gộp phép chiếu tuyến tính của 3 ma trận Q, K, V vào chung 1 tầng Linear để tối ưu tốc độ nhân ma trận
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.resid_dropout = nn.Dropout(dropout)

    # Thực hiện lan truyền tiến tính toán điểm chú ý nhân quả (Causal Attention) bằng Scaled Dot-Product Attention (SDPA)
    def forward(self, x):
        # Chiếu tensor đầu vào (Batch, Time, Channel) và tách thành 3 thành phần truy vấn (Q), khóa (K), giá trị (V)
        B, T, C = x.size()
        q, k, v = self.qkv_proj(x).split(self.embed_dim, dim=2)

        # Định hình lại tensor sang kích thước (B, num_heads, T, head_dim) để tính Attention độc lập trên từng đầu
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Tính Scaled Dot-Product Attention có mặt nạ nhân quả (is_causal=True) ngăn nhìn trước tương lai
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )

        # Ghép nối (Concatenate) kết quả từ tất cả các đầu chú ý và đi qua tầng chiếu tuyến tính đầu ra
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(y))


# Khối giải mã Transformer chuẩn kiến trúc Pre-LN (LayerNorm đặt trước Attention và MLP)
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)

        # Mạng truyền thẳng (Feed-Forward MLP) mở rộng chiều ẩn gấp 4 lần với hàm kích hoạt phi tuyến GELU
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    # Lan truyền tiến qua nhánh Self-Attention và MLP kết hợp liên kết tắt (Residual Connection) chống suy giảm đạo hàm
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# Kiến trúc mạng ngôn ngữ tự hồi quy ChessGPT (Decoder-only Transformer) dự đoán phân phối nước đi kế tiếp
class ChessGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_length=Config.CONTEXT_LENGTH,
        embed_dim=Config.EMBED_DIM,
        num_heads=Config.NUM_HEADS,
        num_layers=Config.NUM_LAYERS,
        dropout=Config.DROPOUT,
        pad_id=0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.pad_id = pad_id

        # Tầng nhúng biểu diễn nước đi (Token Embedding) và tầng nhúng vị trí học được (Positional Embedding)
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.pos_embedding = nn.Embedding(context_length, embed_dim)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, dropout) for _ in range(num_layers)]
        )

        # Chuẩn hóa đầu ra và chia sẻ ma trận trọng số (Weight Tying) giữa Token Embedding và tầng chiếu LM Head
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    # Khởi tạo trọng số theo phân phối chuẩn Normal(0, 0.02) và cố định vector 0 cho token đệm <PAD>
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].fill_(0)

    # Lan truyền tiến qua các tầng Transformer tạo Logits và tính hàm mất mát Cross-Entropy khi huấn luyện
    def forward(self, idx, targets=None):
        _, T = idx.size()
        if T > self.context_length:
            idx = idx[:, -self.context_length :]
            T = self.context_length

        # Cộng tổng vector nhúng ngữ nghĩa nước đi và vector nhúng vị trí thứ tự lượt đi trong chuỗi
        positions = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        x = self.drop(self.token_embedding(idx) + self.pos_embedding(positions))

        for block in self.blocks:
            x = block(x)

        logits = self.lm_head(self.ln_f(x))
        loss = None

        # Tính Cross-Entropy Loss (bỏ qua <PAD>) kết hợp làm mượt nhãn (Label Smoothing 0.03) chống quá khớp
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                targets.view(-1),
                ignore_index=self.pad_id,
                label_smoothing=0.03,
            )

        return logits, loss
