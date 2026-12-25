"""Export the DISK feature detector and LightGlue ('disk' weights) from kornia to ONNX.

Dev-only: needs torch and kornia (``pip install valis-wsi[torch]``) plus ``onnx``.
At runtime valis only needs ``onnxruntime`` (see ``valis/ort_models.py``).

    python tools/export_onnx.py --out valis/models

The weights are kornia's: ``DISK.from_pretrained('depth')`` (what ``DiskFD`` used) and
``kornia.feature.LightGlueMatcher('disk')``, so the ONNX models compute the same thing.

Files written to ``--out``::

    disk_depth.onnx              DISK U-Net: image (1, 3, H, W), H and W multiples of 16
                                 -> heatmap (1, 1, H, W), descriptors (1, 128, H, W).
                                 Padding, NMS, top-k and descriptor sampling run in numpy
                                 (`valis.ort_models.disk_detect`), exactly as kornia does.
    lightglue_disk/encode.onnx   input projection + positional encoding of one image
    lightglue_disk/layer{i}.onnx transformer layer i (self + cross attention). Layers 0..7 also
                                 output the token confidences and matchability used for
                                 early stopping / point pruning.
    lightglue_disk/assign.onnx   match assignment head of layer `layer` (weights of all layers
                                 stacked, selected by an input) + argmax for mutual matching.
    manifest.json                versions and sha256 of every file

Attention is exported as onnxruntime's fused ``com.microsoft.MultiHeadAttention`` op
(``--attention mha``, default), which runs a memory-efficient (flash) attention kernel on
CPU: on 3000-keypoint images it was ~1.5x faster than standard ONNX ops (``--attention
sdpa``) and does not materialize the (heads, N, M) attention matrices.

Why LightGlue is split per layer: kornia's LightGlue stops early when enough points are
confident ("adaptive depth", depth_confidence=0.95) and on CPU prunes confidently
unmatchable points after every layer ("adaptive width", width_confidence=0.99). Both are
data-dependent control flow that a single ONNX graph cannot express without changing the
results (LightGlue-ONNX by fabio-sim exports with both disabled). Exporting each layer
separately lets `valis.ort_models.LightGlueOrt` run the same loop in numpy, so the ONNX
pipeline makes the same decisions as kornia on CPU, keeps the speed benefit of
pruning, and has fully dynamic numbers of keypoints.
"""
import argparse
import hashlib
import json
import os

import torch
import torch.nn.functional as F
from torch import nn

import kornia
from kornia.feature import DISK, LightGlueMatcher
from kornia.feature.lightglue import apply_cached_rotary_emb

OPSET = 17


class DiskUnet(nn.Module):
    def __init__(self, disk):
        super().__init__()
        self.disk = disk

    def forward(self, image):
        heatmap, descriptors = self.disk.heatmap_and_dense_descriptors(image)
        return heatmap, descriptors


class Encode(nn.Module):
    def __init__(self, lg):
        super().__init__()
        self.input_proj = lg.input_proj
        self.posenc = lg.posenc

    def forward(self, kpts, desc):
        # kpts: (1, N, 2) keypoints already normalized to [-1, 1]; desc (1, N, 128)
        return self.input_proj(desc), self.posenc(kpts)


# How attention is exported: "mha" = onnxruntime's fused com.microsoft.MultiHeadAttention
# (memory-efficient flash attention on CPU, no (N x N) matrices); "sdpa" = standard ONNX ops
# (MatMul / Softmax / MatMul), which materialize the attention matrices.
ATTENTION = "mha"


class _MultiHeadAttention(torch.autograd.Function):
    """softmax(q k^T / sqrt(d)) v on (B, N, heads * d) inputs, exported as
    com.microsoft.MultiHeadAttention"""

    @staticmethod
    def forward(ctx, q, k, v, num_heads):
        q, k, v = (t.unflatten(-1, (num_heads, -1)).transpose(1, 2) for t in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(start_dim=-2)

    @staticmethod
    def symbolic(g, q, k, v, num_heads):
        out = g.op("com.microsoft::MultiHeadAttention", q, k, v, num_heads_i=num_heads)
        out.setType(q.type())
        return out


def attention(q, k, v, heads):
    """Scaled dot product attention of (B, heads, N, d) tensors. Returns (B, N, heads * d)"""
    if ATTENTION == "mha":
        q, k, v = (t.transpose(1, 2).flatten(start_dim=-2) for t in (q, k, v))
        return _MultiHeadAttention.apply(q, k, v, heads)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(start_dim=-2)


def self_block(block, x, encoding):
    """kornia's SelfBlock without a mask (on CPU kornia uses scaled_dot_product_attention)"""
    qkv = block.Wqkv(x)
    qkv = qkv.unflatten(-1, (block.num_heads, -1, 3)).transpose(1, 2)
    q, k, v = qkv[..., 0], qkv[..., 1], qkv[..., 2]
    q = apply_cached_rotary_emb(encoding, q)
    k = apply_cached_rotary_emb(encoding, k)
    message = block.out_proj(attention(q, k, v, block.num_heads))
    return x + block.ffn(torch.cat([x, message], -1))


def cross_block(block, x0, x1):
    """kornia's CrossBlock without a mask, with the attention written as two
    scaled-dot-product attentions (what valis' `_SDPACrossBlock` ran on CPU). Mathematically
    the same as kornia's einsum formulation."""
    qk0, qk1 = block.to_qk(x0), block.to_qk(x1)
    v0, v1 = block.to_v(x0), block.to_v(x1)
    qk0, qk1, v0, v1 = (t.unflatten(-1, (block.heads, -1)).transpose(1, 2) for t in (qk0, qk1, v0, v1))
    m0 = attention(qk0, qk1, v1, block.heads)
    m1 = attention(qk1, qk0, v0, block.heads)
    m0, m1 = block.to_out(m0), block.to_out(m1)
    x0 = x0 + block.ffn(torch.cat([x0, m0], -1))
    x1 = x1 + block.ffn(torch.cat([x1, m1], -1))
    return x0, x1


class Layer(nn.Module):
    def __init__(self, lg, i):
        super().__init__()
        self.last = i == lg.conf.n_layers - 1
        self.transformer = lg.transformers[i]
        if not self.last:
            self.token = lg.token_confidence[i]
            self.assignment = lg.log_assignment[i]

    def forward(self, desc0, desc1, enc0, enc1):
        desc0 = self_block(self.transformer.self_attn, desc0, enc0)
        desc1 = self_block(self.transformer.self_attn, desc1, enc1)
        desc0, desc1 = cross_block(self.transformer.cross_attn, desc0, desc1)
        if self.last:
            return desc0, desc1
        token0, token1 = self.token(desc0, desc1)
        match0 = self.assignment.get_matchability(desc0)
        match1 = self.assignment.get_matchability(desc1)
        return desc0, desc1, token0, token1, match0, match1


class Assign(nn.Module):
    """`MatchAssignment` of layer `layer` followed by the argmax part of kornia's
    `filter_matches`. The thresholding / mutual check is done in numpy."""

    def __init__(self, lg):
        super().__init__()
        la = lg.log_assignment
        self.register_buffer("proj_w", torch.stack([m.final_proj.weight.detach() for m in la]))
        self.register_buffer("proj_b", torch.stack([m.final_proj.bias.detach() for m in la]))
        self.register_buffer("match_w", torch.stack([m.matchability.weight.detach() for m in la]))
        self.register_buffer("match_b", torch.stack([m.matchability.bias.detach() for m in la]))
        self.dim = la[0].dim

    def forward(self, desc0, desc1, layer):
        idx = layer.reshape(1)
        pw = torch.index_select(self.proj_w, 0, idx)[0]
        pb = torch.index_select(self.proj_b, 0, idx)[0]
        mw = torch.index_select(self.match_w, 0, idx)[0]
        mb = torch.index_select(self.match_b, 0, idx)[0]
        mdesc0 = F.linear(desc0, pw, pb) / self.dim ** 0.25
        mdesc1 = F.linear(desc1, pw, pb) / self.dim ** 0.25
        sim = torch.einsum("bmd,bnd->bmn", mdesc0, mdesc1)
        z0 = F.linear(desc0, mw, mb)
        z1 = F.linear(desc1, mw, mb)
        certainties = F.logsigmoid(z0) + F.logsigmoid(z1).transpose(1, 2)
        scores = F.log_softmax(sim, 2) + F.log_softmax(sim, 1) + certainties
        max0, m0 = scores.max(2)
        m1 = scores.max(1).indices
        return m0, m1, max0


def _export(module, args, path, input_names, output_names, dynamic_axes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with torch.no_grad():  # not inference_mode: the custom attention op must be traced
        torch.onnx.export(module, args, path, input_names=input_names, output_names=output_names,
                          dynamic_axes=dynamic_axes, opset_version=OPSET, do_constant_folding=True,
                          custom_opsets={"com.microsoft": 1}, dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(path))
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB)")


def export_disk(out_dir):
    disk = DISK.from_pretrained("depth").eval()
    img = torch.rand(1, 3, 256, 320)
    _export(DiskUnet(disk).eval(), (img,), os.path.join(out_dir, "disk_depth.onnx"),
            ["image"], ["heatmap", "descriptors"],
            {"image": {2: "H", 3: "W"}, "heatmap": {2: "H", 3: "W"}, "descriptors": {2: "H", 3: "W"}})


def export_lightglue(out_dir):
    lg = LightGlueMatcher("disk").matcher.eval()
    conf = lg.conf
    assert not conf.add_scale_ori and not conf.add_laf, "disk LightGlue uses keypoint positions only"
    d = os.path.join(out_dir, "lightglue_disk")
    n0, n1 = 300, 250
    k0, k1 = torch.rand(1, n0, 2) * 2 - 1, torch.rand(1, n1, 2) * 2 - 1
    x0 = F.normalize(torch.randn(1, n0, conf.input_dim), dim=-1)
    x1 = F.normalize(torch.randn(1, n1, conf.input_dim), dim=-1)

    _export(Encode(lg).eval(), (k0, x0), os.path.join(d, "encode.onnx"),
            ["keypoints", "descriptors"], ["desc", "encoding"],
            {"keypoints": {1: "N"}, "descriptors": {1: "N"}, "desc": {1: "N"}, "encoding": {3: "N"}})

    with torch.inference_mode():
        desc0, enc0 = Encode(lg)(k0, x0)
        desc1, enc1 = Encode(lg)(k1, x1)
    for i in range(conf.n_layers):
        layer = Layer(lg, i).eval()
        outs = ["new_desc0", "new_desc1"] + ([] if layer.last else ["token0", "token1", "match0", "match1"])
        axes = {"desc0": {1: "N0"}, "desc1": {1: "N1"}, "enc0": {3: "N0"}, "enc1": {3: "N1"},
                "new_desc0": {1: "N0"}, "new_desc1": {1: "N1"},
                "token0": {1: "N0"}, "token1": {1: "N1"}, "match0": {1: "N0"}, "match1": {1: "N1"}}
        ins = ["desc0", "desc1", "enc0", "enc1"]
        _export(layer, (desc0, desc1, enc0, enc1), os.path.join(d, f"layer{i}.onnx"),
                ins, outs, {k: v for k, v in axes.items() if k in ins + outs})

    _export(Assign(lg).eval(), (desc0, desc1, torch.tensor(conf.n_layers - 1, dtype=torch.int64)),
            os.path.join(d, "assign.onnx"), ["desc0", "desc1", "layer"], ["m0", "m1", "max0"],
            {"desc0": {1: "N0"}, "desc1": {1: "N1"}, "m0": {1: "N0"}, "m1": {1: "N1"}, "max0": {1: "N0"}})

    # Everything the numpy driver needs to reproduce kornia's control flow
    return {
        "n_layers": conf.n_layers,
        "depth_confidence": conf.depth_confidence,
        "width_confidence": conf.width_confidence,
        "filter_threshold": conf.filter_threshold,
        "confidence_thresholds": [float(x) for x in lg.confidence_thresholds],
        # kornia prunes on CPU whenever there are more than -1 points, i.e. always
        "pruning_keypoint_threshold": lg.pruning_keypoint_thresholds["cpu"],
    }


def main():
    global ATTENTION
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "valis", "models"))
    p.add_argument("--attention", choices=["mha", "sdpa"], default=ATTENTION,
                   help="mha: onnxruntime's fused MultiHeadAttention (default); sdpa: standard ONNX ops only")
    args = p.parse_args()
    ATTENTION = args.attention
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)

    export_disk(out)
    lg_conf = export_lightglue(out)

    files = {}
    for root, _, names in os.walk(out):
        for n in sorted(names):
            if n.endswith(".onnx"):
                f = os.path.join(root, n)
                rel = os.path.relpath(f, out).replace(os.sep, "/")
                files[rel] = {"sha256": hashlib.sha256(open(f, "rb").read()).hexdigest(),
                              "bytes": os.path.getsize(f)}
    manifest = {"format": 1, "kornia": kornia.__version__, "torch": torch.__version__, "opset": OPSET,
                "attention": ATTENTION,
                "disk": {"checkpoint": "depth", "desc_dim": 128},
                "lightglue_disk": lg_conf, "files": files}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    total = sum(v["bytes"] for v in files.values())
    print(f"wrote manifest.json; {len(files)} models, {total / 1e6:.1f} MB in total")


if __name__ == "__main__":
    main()
