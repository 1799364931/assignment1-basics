import torch
import torch.nn as nn
import math


class Linear(nn.Module):
    def __init__(self, in_features, out_freatures, device=None, dtype=None):
        super().__init__()
        self.weight = torch.empty(
            out_freatures, in_features, dtype=dtype, device=device
        )
        std = 2 / (in_features + out_freatures)
        nn.init.trunc_normal_(self.weight, mean=0, std=std, a=-3 * std, b=3 * std)
        self.weight = nn.Parameter(
            self.weight,
            requires_grad=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


class Embedding(nn.Module):
    def __init__(self, vocab_size, d_model, device=None, dtype=None):
        super().__init__()
        self.weight = torch.empty(vocab_size, d_model, dtype=dtype, device=device)
        nn.init.trunc_normal_(self.weight, mean=0, std=1, a=-3, b=3)
        self.weight = nn.Parameter(
            self.weight,
            requires_grad=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight[x]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.gain = nn.Parameter(torch.randn(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms_x = torch.sqrt(torch.pow(x, 2).mean(dim=-1, keepdim=True) + self.eps)
        x = (x * self.gain) / rms_x

        x = x.to(in_dtype)
        return x


class SiLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, dtype=dtype, device=device)
        self.w2 = Linear(d_ff, d_model, dtype=dtype, device=device)
        self.w3 = Linear(d_model, d_ff, dtype=dtype, device=device)

        self.silu = SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x = (batch,seq_len,d_model)
        # w1_weight = (d_ff,d_model)

        return self.w2(
            # (batch,seq_len,d_ff)
            self.silu(self.w1(x))
            * (self.w3(x))
        )


class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()

        def sita(i, k):
            return i / pow(theta, (2 * (k + 1) - 2) / d_k)

        # cos[i][k]
        m_k = d_k // 2
        self.register_buffer(
            "cos",
            torch.tensor(
                [
                    [math.cos(sita(i, k)) for k in range(m_k)]
                    for i in range(max_seq_len)
                ],
                device=device,
            ),
            persistent=False,
        )

        self.register_buffer(
            "sin",
            torch.tensor(
                [
                    [math.sin(sita(i, k)) for k in range(m_k)]
                    for i in range(max_seq_len)
                ],
                device=device,
            ),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:

        # 高级索引

        cos = self.cos[token_positions]
        sin = self.sin[token_positions]

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        out_even = cos * x_even - sin * x_odd
        out_odd = sin * x_even + cos * x_odd

        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def softmax(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
    x = x - torch.max(x, dim=dim, keepdim=True).values
    x = torch.exp(x) / torch.exp(x).sum(dim=dim, keepdim=True)
    return x


def scaled_dot_product_attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:

    atten_score = Q @ K.transpose(-1, -2)
    if mask is not None:
        atten_score = atten_score.masked_fill(mask.logical_not().bool(), -torch.inf)

    return softmax(atten_score / math.sqrt(K.shape[-1]), dim=-1) @ V


class MutilHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
    ):
        super().__init__()
        self.W_q = nn.Parameter(torch.randn(d_model, d_model))
        self.W_k = nn.Parameter(torch.randn(d_model, d_model))
        self.W_v = nn.Parameter(torch.randn(d_model, d_model))
        self.W_o = nn.Parameter(torch.randn(d_model, d_model))
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # self.register_buffer("mask",torch.ones())

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        Q: torch.Tensor = x @ self.W_q.T
        K: torch.Tensor = x @ self.W_k.T
        V: torch.Tensor = x @ self.W_v.T
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim)

        Q = Q.transpose(-2, -3)
        K = K.transpose(-2, -3)
        V = V.transpose(-2, -3)

        mask = torch.tril(torch.ones(seq_len, seq_len), diagonal=0).bool()
        ctx_vec = scaled_dot_product_attention(Q, K, V, mask)
        ctx_vec = (
            ctx_vec.transpose(-2, -3).contiguous().view(batch_size, seq_len, d_model)
        )

        # (...,...,seq_len,head_dim)
        # (...,...,seq_len,seq_len)
        #
        # (batch_size,n_head,seq_len,head_dim)
        # ctx_vec = scaled_dot_product_attention(Q, K, V, mask)

        return ctx_vec @ self.W_o.T


class MutilHeadSelfAttentionRoPE(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int, theta: float):
        super().__init__()
        self.W_q = nn.Parameter(torch.randn(d_model, d_model))
        self.W_k = nn.Parameter(torch.randn(d_model, d_model))
        self.W_v = nn.Parameter(torch.randn(d_model, d_model))
        self.W_o = nn.Parameter(torch.randn(d_model, d_model))
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.register_buffer(
            "mask",
            torch.tril(
                torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=0
            ),
            persistent=False,
        )
        self.rope = RoPE(theta, self.head_dim, max_seq_len)

    def forward(self, x, token_positions=None):
        batch_size, seq_len, d_model = x.shape
        Q: torch.Tensor = x @ self.W_q.T
        K: torch.Tensor = x @ self.W_k.T
        V: torch.Tensor = x @ self.W_v.T

        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim)

        Q = Q.transpose(-2, -3)
        K = K.transpose(-2, -3)
        V = V.transpose(-2, -3)

        if token_positions is None:
            token_positions = torch.arange(seq_len)

        Q = self.rope(Q, token_positions)
        K = self.rope(K, token_positions)

        mask = torch.tril(torch.ones(seq_len, seq_len), diagonal=0).bool()
        ctx_vec = scaled_dot_product_attention(Q, K, V, mask)
        ctx_vec = (
            ctx_vec.transpose(-2, -3).contiguous().view(batch_size, seq_len, d_model)
        )

        # (...,...,seq_len,head_dim)
        # (...,...,seq_len,seq_len)
        #
        # (batch_size,n_head,seq_len,head_dim)
        # ctx_vec = scaled_dot_product_attention(Q, K, V, mask)

        return ctx_vec @ self.W_o.T


class TransformerBlock(nn.Module):

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, theta: float, max_seq_len: int
    ):
        super().__init__()
        self.mha_rope = MutilHeadSelfAttentionRoPE(
            d_model, num_heads, max_seq_len, theta
        )
        self.ffn = FFN(d_model, d_ff)
        self.rmsnorm1 = RMSNorm(d_model)
        self.rmsnorm2 = RMSNorm(d_model)

    def forward(self, x: torch.Tensor, token_position: torch.Tensor | None = None):
        shortcut = x
        x = self.rmsnorm1(x)
        x = self.mha_rope(x, token_position)
        x = x + shortcut

        shortcut = x
        x = self.rmsnorm2(x)
        x = self.ffn(x)
        x = x + shortcut
        return x


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float,
    ):
        super().__init__()
        self.tok_emb = Embedding(vocab_size, d_model)
        self.blks = torch.nn.ModuleList(
            [
                TransformerBlock(d_model, num_heads, d_ff, theta, context_length)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.out_head = Linear(d_model, vocab_size)

    def forward(self, x, token_position=None):
        x = self.tok_emb(x)
        for blks in self.blks:
            x = blks(x, token_position)
        x = self.final_norm(x)
        x = self.out_head(x)
        return x
