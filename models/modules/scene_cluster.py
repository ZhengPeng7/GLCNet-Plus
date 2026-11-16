import torch
import torch.nn.functional as F


def frame_token_means(feat, image_shapes, stride=16):
    """(B, C) fp32 mean of each frame's valid stride-16 tokens (padding sits at the bottom / right)."""
    rows = []
    for f, (h, w) in zip(feat, image_shapes):
        th, tw = max(h // stride, 1), max(w // stride, 1)
        rows.append(f[:, :th, :tw].float().mean(dim=(1, 2)))
    return torch.stack(rows)


def frame_scene_codes(feat, image_shapes):
    """(B, C) fp32 L2-normalised mean valid stride-16 token of each frame: the code scene clusters are fitted and assigned on."""
    with torch.autocast(device_type=feat.device.type, enabled=False):
        return F.normalize(frame_token_means(feat, image_shapes), dim=1)


def squared_distances(codes, centroids):
    """(N, K) fp32 squared Euclidean distances between codes and centroids."""
    x, c = codes.float(), centroids.float()
    return ((x * x).sum(1, keepdim=True) - 2.0 * x @ c.t() + (c * c).sum(1).unsqueeze(0)).clamp(min=0.0)


def nearest_cluster(codes, centroids):
    """(N,) index of each code's nearest centroid."""
    return squared_distances(codes, centroids).argmin(1)


def kmeans(codes, k, seed, iters=100):
    """Seeded k-means++ initialisation, then Lloyd iterations until the assignment stops changing (an emptied cluster keeps its
    centroid). codes (N, C) fp32 on the CPU; own generator, global RNG untouched. Returns (centroids, assignment, iterations)."""
    assert len(codes) >= k, f'k-means: {len(codes)} codes for {k} clusters'
    g = torch.Generator().manual_seed(seed)
    centroids = codes[torch.randint(len(codes), (1,), generator=g)]
    for _ in range(1, k):
        d = squared_distances(codes, centroids).min(1).values
        centroids = torch.cat([centroids, codes[torch.multinomial(d / d.sum(), 1, generator=g)]])
    assign = nearest_cluster(codes, centroids)
    for it in range(1, iters + 1):
        counts = torch.bincount(assign, minlength=k)
        sums = torch.zeros_like(centroids).index_add_(0, assign, codes)
        centroids = torch.where((counts > 0).unsqueeze(1), sums / counts.clamp(min=1).unsqueeze(1).float(), centroids)
        new = nearest_cluster(codes, centroids)
        if torch.equal(new, assign):
            break
        assign = new
    return centroids, assign, it
