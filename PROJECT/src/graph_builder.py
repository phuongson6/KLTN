"""
graph_builder.py - SPRINT 2: Chuyển đổi Ảnh thành Đồ thị (Patch Embedding & k-NN Graph)

Thực hiện Bước 1 và Bước 2 trong đề cương:
  - Bước 1 (PatchEmbedding):
      Chia ảnh (B, 3, 32, 32) thành 64 patches (mỗi patch 4x4x3 = 48 giá trị),
      đưa qua lớp Linear(48 -> D) và cộng Positional Embedding để tạo 64 Nodes.
      Output: nodes có shape (B, 64, D)
  - Bước 2 (knn_graph_construction):
      Tính khoảng cách Euclidean đôi một giữa 64 Nodes, tìm k láng giềng gần nhất
      cho mỗi Node.
      Output: knn_idx có shape (B, 64, k) chứa chỉ số của k hàng xóm gần nhất.
"""
import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """
    Bước 1: Chia bức ảnh HxW thành các patches pxp và dùng lớp Linear
    chuyển mỗi patch thành một vector đặc trưng chiều D (mỗi patch = 1 Node).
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
        assert img_size % patch_size == 0, "Kích thước ảnh phải chia hết cho kích thước patch!"

        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size          # 32 // 4 = 8
        self.num_patches = self.grid_size ** 2           # 8 * 8 = 64 nodes
        self.patch_dim = in_channels * (patch_size ** 2) # 3 * 4 * 4 = 48 giá trị/patch
        self.embed_dim = embed_dim
        self.use_pos_embed = use_pos_embed

        # Lớp Linear chuyển vector điểm ảnh thô (48 chiều) -> vector đặc trưng Node (D chiều)
        self.proj = nn.Linear(self.patch_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

        # Mã hóa vị trí (Positional Embedding) giúp Node nhớ vị trí không gian trên ảnh
        if use_pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.register_parameter("pos_embed", None)

    def extract_raw_patches(self, x: torch.Tensor) -> torch.Tensor:
        """
        Cắt ảnh thành 64 mảnh phẳng.
        Input : x       shape (B, 3, 32, 32)
        Output: patches shape (B, 64, 48)
        """
        B, C, H, W = x.shape
        p = self.patch_size
        assert (H, W) == (self.img_size, self.img_size), f"Kích thước ảnh phải là {self.img_size}x{self.img_size}"

        # Cắt lưới (B, C, 8, p, 8, p) -> đổi trục (B, 8, 8, C, p, p) -> làm phẳng (B, 64, 48)
        patches = x.unfold(2, p, p).unfold(3, p, p)
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
        patches = patches.view(B, self.num_patches, self.patch_dim)
        return patches

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input : x     shape (B, 3, 32, 32)
        Output: nodes shape (B, 64, D)
        """
        raw_patches = self.extract_raw_patches(x)  # (B, 64, 48)
        nodes = self.proj(raw_patches)             # (B, 64, D)
        nodes = self.norm(nodes)
        if self.use_pos_embed and self.pos_embed is not None:
            nodes = nodes + self.pos_embed         # (B, 64, D)

        assert nodes.shape == (x.size(0), self.num_patches, self.embed_dim)
        return nodes


def knn_graph_construction(
    nodes: torch.Tensor,
    k: int = 4,
    return_dist: bool = False,
):
    """
    Bước 2: Xây dựng đồ thị bằng cách nối mỗi Node với k Node gần nhất (k-NN)
    dựa trên khoảng cách Euclidean giữa các vector đặc trưng.

    Input:
      - nodes: Tensor đặc trưng của các Node, shape (B, N, D) = (B, 64, D)
      - k    : Số láng giềng gần nhất cần nối (ví dụ k=4 hoặc k=8)

    Output:
      - knn_idx : Chỉ số của k hàng xóm gần nhất cho mỗi Node, shape (B, N, k)
      - knn_dist: (tùy chọn) Khoảng cách Euclidean tương ứng, shape (B, N, k)
    """
    B, N, D = nodes.shape
    assert 1 <= k < N, f"Số láng giềng k={k} phải nằm trong khoảng [1, {N-1}]"

    # Tính ma trận khoảng cách Euclidean đôi một: dist[b, i, j] = ||node_i - node_j||_2
    # Shape: (B, N, N) = (B, 64, 64)
    dist = torch.cdist(nodes, nodes, p=2.0)

    # Đặt khoảng cách từ mỗi Node tới chính nó (đường chéo chính) = +vô cùng
    # để một Node không tự chọn chính nó làm hàng xóm.
    eye_mask = torch.eye(N, device=nodes.device, dtype=torch.bool).unsqueeze(0)  # (1, N, N)
    dist = dist.masked_fill(eye_mask, float("inf"))

    # Lấy k Node có khoảng cách nhỏ nhất (largest=False)
    knn_dist, knn_idx = torch.topk(dist, k=k, dim=-1, largest=False, sorted=True)

    assert knn_idx.shape == (B, N, k)
    if return_dist:
        return knn_idx, knn_dist
    return knn_idx


def knn_to_adj_matrix(
    knn_idx: torch.Tensor,
    num_nodes: int = 64,
    add_self_loops: bool = True,
    symmetric: bool = True,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Chuyển danh sách k-NN (B, N, k) thành ma trận kề chuẩn hóa (B, N, N) cho GCN:
      A_hat = D_tilde^(-1/2) * (A_sym + I) * D_tilde^(-1/2).

    Input : knn_idx shape (B, N, k)
    Output: adj     shape (B, N, N)
    """
    B, N, _ = knn_idx.shape
    assert N == num_nodes, f"Số nút ({N}) phải khớp num_nodes={num_nodes}"

    adj = torch.zeros(B, N, N, device=knn_idx.device, dtype=torch.float32)
    adj.scatter_(-1, knn_idx, 1.0)

    if symmetric:
        adj = torch.maximum(adj, adj.transpose(1, 2))

    if add_self_loops:
        eye_mask = torch.eye(N, device=adj.device, dtype=torch.bool).unsqueeze(0)
        adj = adj.masked_fill(eye_mask, 1.0)

    if normalize:
        deg = adj.sum(dim=-1).clamp(min=1e-6)
        deg_inv_sqrt = deg.pow(-0.5)
        adj = deg_inv_sqrt.unsqueeze(-1) * adj * deg_inv_sqrt.unsqueeze(-2)

    assert adj.shape == (B, N, N)
    assert torch.isfinite(adj).all(), "Ma trận kề chứa giá trị NaN hoặc Inf!"
    return adj


def knn_to_attention_mask(
    knn_idx: torch.Tensor,
    num_nodes: int = 64,
    add_self_loops: bool = True,
) -> torch.Tensor:
    """
    Chuyển danh sách k-NN (B, N, k) thành mặt nạ chú ý boolean (B, N, N) cho GAT.
    Giá trị True cho phép nút i chú ý tới nút j (thuộc N(i) hợp {i}).

    Input : knn_idx shape (B, N, k)
    Output: mask    shape (B, N, N), dtype=torch.bool
    """
    B, N, _ = knn_idx.shape
    assert N == num_nodes, f"Số nút ({N}) phải khớp num_nodes={num_nodes}"

    mask = torch.zeros(B, N, N, device=knn_idx.device, dtype=torch.bool)
    mask.scatter_(-1, knn_idx, True)

    if add_self_loops:
        eye_mask = torch.eye(N, device=mask.device, dtype=torch.bool).unsqueeze(0)
        mask = mask | eye_mask

    assert mask.shape == (B, N, N) and mask.dtype == torch.bool
    return mask
