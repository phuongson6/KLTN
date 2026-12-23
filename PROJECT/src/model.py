"""
model.py - SPRINT 3 / GATE 2: Kiến trúc Vision GNN hoàn chỉnh trên PyTorch thuần.

Cài đặt đủ 5 bước theo Tensor Shape Contract:
  - Bước 1 (PatchEmbedding)        : (B, 3, 32, 32) -> (B, 64, D)  [từ src.graph_builder]
  - Bước 2 (knn_graph_construction): (B, 64, D)     -> (B, 64, k)  [Dynamic k-NN mỗi tầng]
  - Bước 3 (GNNBlock: GCN / GAT)   : (B, 64, D)     -> (B, 64, D)  [Pre-LN + GNN + FFN + Residual]
  - Bước 4 (ReadoutLayer - GAP)    : (B, 64, D)     -> (B, D)
  - Bước 5 (MLPHead)               : (B, D)         -> (B, 10)
"""
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from src.graph_builder import (
    PatchEmbedding,
    knn_graph_construction,
    knn_to_adj_matrix,
    knn_to_attention_mask,
)


class ConvPatchStem(nn.Module):
    """
    Bước 1 (cải tiến): Trích xuất đặc trưng cục bộ bằng Conv Stem (giống GreedyViG/SAG-ViT)
    để thay thế phép chiếu tuyến tính PatchEmbedding trên đồ thị thuần.

    Input : images shape (B, 3, H, W)
    Output: nodes  shape (B, N, D) với N = (H // patch_size) * (W // patch_size)
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 128,
        use_pos_embed: bool = True,
    ) -> None:
        super().__init__()
        # Import cục bộ để tránh circular import với src.papers.* (vốn import MLPHead từ src.model)
        from src.papers.common import build_conv_stem

        assert img_size % patch_size == 0, (
            f"img_size ({img_size}) phải chia hết cho patch_size ({patch_size})"
        )
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.embed_dim = embed_dim

        self.stem = build_conv_stem(
            in_channels=in_channels,
            embed_dim=embed_dim,
            downsample_factor=patch_size,
        )
        if use_pos_embed:
            self.pos_embed: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(1, self.num_patches, embed_dim)
            )
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.pos_embed = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input : x     shape (B, C, H, W)
        Output: nodes shape (B, N, D)
        """
        feat = self.stem(x)  # (B, D, grid, grid)
        nodes = feat.flatten(2).transpose(1, 2)  # (B, N, D)
        if self.pos_embed is not None:
            nodes = nodes + self.pos_embed
        assert nodes.shape == (x.size(0), self.num_patches, self.embed_dim), (
            f"Sai shape đầu ra ConvPatchStem: {nodes.shape}"
        )
        return nodes


class GCNLayer(nn.Module):
    """
    Bước 3a: Tầng Tích chập Đồ thị (Graph Convolutional Network - Kipf & Welling, ICLR 2017).

    Công thức:
        H' = D_tilde^(-1/2) * (A_sym + I) * D_tilde^(-1/2) * X * W
    """

    def __init__(self, embed_dim: int = 128, dropout: float = 0.0) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor, knn_idx: torch.Tensor) -> torch.Tensor:
        """
        Input : x       shape (B, N, D), knn_idx shape (B, N, k)
        Output: out     shape (B, N, D)
        """
        B, N, D = x.shape
        adj = knn_to_adj_matrix(
            knn_idx,
            num_nodes=N,
            add_self_loops=True,
            symmetric=True,
            normalize=True,
        )  # (B, N, N)
        h = self.linear(self.dropout(x))  # (B, N, D)
        out = torch.bmm(adj, h)           # (B, N, D)
        assert out.shape == (B, N, D), f"Sai shape đầu ra GCNLayer: {out.shape}"
        return out


class GATLayer(nn.Module):
    """
    Bước 3b: Tầng Chú ý Đồ thị đa đầu (Graph Attention Network - Veličković et al., ICLR 2018).

    Tính hệ số chú ý trên lân cận N(u) U {u}:
        alpha_{u,v} = softmax_v( LeakyReLU( a^T [W x_u || W x_v] ) )
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, f"embed_dim ({embed_dim}) phải chia hết cho num_heads ({num_heads})"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(1, num_heads, 1, self.head_dim))
        self.attn_dst = nn.Parameter(torch.empty(1, num_heads, 1, self.head_dim))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)
        self.attn_drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        knn_idx: torch.Tensor,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Input : x       shape (B, N, D), knn_idx shape (B, N, k)
        Output: out     shape (B, N, D) (kèm alpha shape (B, H, N, N) nếu return_attn=True)
        """
        B, N, D = x.shape
        H, d_h = self.num_heads, self.head_dim

        # Chiếu tuyến tính và tách H đầu chú ý: (B, H, N, d_h)
        h = self.proj(x).view(B, N, H, d_h).transpose(1, 2)

        # Tính điểm tương thích cặp nút tương đương a^T [W x_u || W x_v]
        e_src = (h * self.attn_src).sum(dim=-1, keepdim=True)                # (B, H, N, 1)
        e_dst = (h * self.attn_dst).sum(dim=-1, keepdim=True).transpose(-1, -2)  # (B, H, 1, N)
        scores = self.leaky_relu(e_src + e_dst)                              # (B, H, N, N)

        # Chỉ giữ lại cạnh trong k-NN hợp self-loop; các cặp còn lại gán -inf trước softmax
        mask = knn_to_attention_mask(knn_idx, num_nodes=N, add_self_loops=True)  # (B, N, N)
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))

        alpha = torch.softmax(scores, dim=-1)                                # (B, H, N, N)
        alpha_drop = self.attn_drop(alpha)

        out = torch.matmul(alpha_drop, h)                                    # (B, H, N, d_h)
        out = out.transpose(1, 2).contiguous().view(B, N, D)                 # (B, N, D)
        out = self.out_proj(out)                                             # (B, N, D)

        assert out.shape == (B, N, D), f"Sai shape đầu ra GATLayer: {out.shape}"
        if return_attn:
            return out, alpha
        return out


class GNNBlock(nn.Module):
    """
    Khối xử lý đồ thị theo cấu trúc Grapher + FFN (kế thừa ViG - Han et al., 2022):
        Y = X + Dropout(GELU(GNN(LayerNorm(X), knn_idx)))
        Z = Y + FFN(LayerNorm(Y))
    """

    def __init__(
        self,
        embed_dim: int = 128,
        k: int = 4,
        gnn_type: str = "gcn",
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        dynamic_graph: bool = True,
    ) -> None:
        super().__init__()
        gnn_type = gnn_type.lower()
        assert gnn_type in ("gcn", "gat"), f"gnn_type phải là 'gcn' hoặc 'gat', nhận '{gnn_type}'"

        self.embed_dim = embed_dim
        self.k = k
        self.gnn_type = gnn_type
        self.dynamic_graph = dynamic_graph

        self.norm1 = nn.LayerNorm(embed_dim)
        if gnn_type == "gcn":
            self.gnn: nn.Module = GCNLayer(embed_dim=embed_dim, dropout=dropout)
        else:
            self.gnn = GATLayer(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        knn_idx: Optional[torch.Tensor] = None,
        return_graph: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Input : x shape (B, N, D)
        Output: z shape (B, N, D) (kèm knn_idx shape (B, N, k) nếu return_graph=True)
        """
        B, N, D = x.shape
        x_norm = self.norm1(x)
        if self.dynamic_graph or knn_idx is None:
            knn_idx = knn_graph_construction(x_norm, k=self.k)

        gnn_out = self.gnn(x_norm, knn_idx)
        y = x + self.drop1(self.act1(gnn_out))
        z = y + self.ffn(self.norm2(y))

        assert z.shape == (B, N, D), f"Sai shape đầu ra GNNBlock: {z.shape}"
        if return_graph:
            return z, knn_idx
        return z


class ReadoutLayer(nn.Module):
    """
    Bước 4: Gộp toàn bộ N nút đồ thị.
      - 'gap'    : Global Average Pooling -> (B, D) (giữ tương thích checkpoint cũ).
      - 'gap_gmp': Nối Concat(GAP, GMP)   -> (B, 2*D) (giữ cả đặc trưng nền và điểm nổi bật).
    """

    def __init__(self, readout_type: str = "gap") -> None:
        super().__init__()
        readout_type = readout_type.lower()
        assert readout_type in ("gap", "gap_gmp"), (
            f"readout_type phải là 'gap' hoặc 'gap_gmp', nhận '{readout_type}'"
        )
        self.readout_type = readout_type

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        Input : nodes     shape (B, N, D)
        Output: graph_emb shape (B, D) nếu 'gap' hoặc (B, 2*D) nếu 'gap_gmp'
        """
        assert nodes.ndim == 3, f"nodes phải có 3 chiều (B, N, D), nhận {nodes.shape}"
        gap = nodes.mean(dim=1)
        if self.readout_type == "gap":
            assert gap.shape == (nodes.size(0), nodes.size(2))
            return gap
        gmp = nodes.amax(dim=1)
        graph_emb = torch.cat([gap, gmp], dim=-1)
        assert graph_emb.shape == (nodes.size(0), nodes.size(2) * 2)
        return graph_emb


class MLPHead(nn.Module):
    """Bước 5: Đầu phân loại tuyến tính ra num_classes logits (mặc định 10 lớp CIFAR-10)."""

    def __init__(self, embed_dim: int = 128, num_classes: int = 10, dropout: float = 0.1) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, graph_emb: torch.Tensor) -> torch.Tensor:
        """
        Input : graph_emb shape (B, D)
        Output: logits    shape (B, num_classes)
        """
        logits = self.fc(self.drop(self.norm(graph_emb)))
        assert logits.shape == (graph_emb.size(0), self.num_classes)
        return logits


class VisionGNN(nn.Module):
    """
    Mô hình Vision GNN đầy đủ 5 bước cho bài toán phân loại ảnh CIFAR-10 (32x32).
      - Bước 1: PatchEmbedding (32x32 -> 64 patches 4x4 -> nodes (B, 64, D))
      - Bước 2 & 3: L khối GNNBlock với Dynamic k-NN (hoặc Static k-NN) và GCN/GAT + FFN
      - Bước 4: ReadoutLayer (Global Average Pooling -> (B, D))
      - Bước 5: MLPHead ((B, D) -> logits (B, 10))
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 128,
        num_layers: int = 3,
        k: int = 4,
        num_classes: int = 10,
        gnn_type: str = "gcn",
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        dynamic_graph: bool = True,
        use_pos_embed: bool = True,
        use_conv_stem: bool = False,
        readout_type: str = "gap",
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.k = k
        self.num_classes = num_classes
        self.gnn_type = gnn_type.lower()
        self.dynamic_graph = dynamic_graph
        self.use_conv_stem = use_conv_stem
        self.readout_type = readout_type.lower()

        if use_conv_stem:
            self.patch_embed: nn.Module = ConvPatchStem(
                img_size=img_size,
                patch_size=patch_size,
                in_channels=in_channels,
                embed_dim=embed_dim,
                use_pos_embed=use_pos_embed,
            )
        else:
            self.patch_embed = PatchEmbedding(
                img_size=img_size,
                patch_size=patch_size,
                in_channels=in_channels,
                embed_dim=embed_dim,
                use_pos_embed=use_pos_embed,
            )
        self.blocks = nn.ModuleList(
            [
                GNNBlock(
                    embed_dim=embed_dim,
                    k=k,
                    gnn_type=self.gnn_type,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    dynamic_graph=dynamic_graph,
                )
                for _ in range(num_layers)
            ]
        )
        self.readout = ReadoutLayer(readout_type=self.readout_type)
        head_in_dim = embed_dim * 2 if self.readout_type == "gap_gmp" else embed_dim
        self.head = MLPHead(embed_dim=head_in_dim, num_classes=num_classes, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_graphs: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        """
        Input : x      shape (B, 3, 32, 32)
        Output: logits shape (B, 10) (kèm danh sách knn_idx từng tầng nếu return_graphs=True)
        """
        B = x.size(0)
        nodes = self.patch_embed(x)  # (B, 64, D)

        static_knn = None if self.dynamic_graph else knn_graph_construction(nodes, k=self.k)
        graphs: List[torch.Tensor] = []

        for block in self.blocks:
            if return_graphs:
                nodes, layer_knn = block(nodes, knn_idx=static_knn, return_graph=True)
                graphs.append(layer_knn)
            else:
                nodes = block(nodes, knn_idx=static_knn, return_graph=False)

        graph_emb = self.readout(nodes)  # (B, D)
        logits = self.head(graph_emb)    # (B, 10)

        assert logits.shape == (B, self.num_classes), f"Sai shape logits: {logits.shape}"
        if return_graphs:
            return logits, graphs
        return logits


def count_parameters(model: nn.Module) -> int:
    """Đếm tổng số tham số có thể huấn luyện của mô hình."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def describe_architecture(model: VisionGNN) -> Dict[str, Union[int, str, bool]]:
    """Trả về thông tin tóm tắt kiến trúc và số lượng tham số."""
    return {
        "gnn_type": model.gnn_type.upper(),
        "num_nodes": model.patch_embed.num_patches,
        "embed_dim": model.embed_dim,
        "num_layers": model.num_layers,
        "k": model.k,
        "dynamic_graph": model.dynamic_graph,
        "use_conv_stem": model.use_conv_stem,
        "readout_type": model.readout_type,
        "params": count_parameters(model),
    }
