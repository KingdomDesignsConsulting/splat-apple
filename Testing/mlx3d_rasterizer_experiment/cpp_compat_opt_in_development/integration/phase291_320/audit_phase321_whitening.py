"""Independent CPU check of float32 contraction on retained native pixel weights."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from mlx_gs.training import practical_checkpoint
from phase291_320.phase298_pixel_shape_vjp import projected_axes, shape_vjp


def local_coordinates(vectors, axis):
    # Dot and wedge accumulate in float64 then round once as a model of the
    # compensated Metal product difference, not a hardware FMA-order claim.
    x, y = axis.astype(np.float64)
    u = vectors[..., 0].astype(np.float64)
    v = vectors[..., 1].astype(np.float64)
    return np.stack([x*u+y*v, x*v-y*u], axis=-1).astype(np.float32)


def direct(pixels, weight, axes, rotation):
    axes32 = axes.T.astype(np.float32)
    norms = np.linalg.norm(axes32, axis=1)
    longest = int(np.argmax(norms))
    axis = axes32[longest] / norms[longest] if norms[longest] else np.array([1, 0], np.float32)
    local_axes = local_coordinates(axes32, axis)
    pivot = np.float32(.3) + np.sum(local_axes[:, 0]**2)
    ratio = np.dot(*local_axes.T) / pivot
    determinant = np.float32(.09) + np.float32(.3) * np.sum(local_axes**2)
    for i, row in enumerate(axes32):
        for previous in axes32[:i]:
            x, y = row.astype(np.float64)
            u, v = previous.astype(np.float64)
            area = np.float32(x*v-y*u)
            determinant += area*area
    reciprocal = np.float32(1) / np.sqrt(np.array([pivot, determinant/pivot]))

    def whiten(values):
        local = local_coordinates(values, axis)
        local[..., 1] = (local[..., 1].astype(np.float64) -
                        np.float64(ratio)*local[..., 0].astype(np.float64))
        return local * reciprocal

    whitened_pixels = whiten(pixels.astype(np.float32))
    projection = whitened_pixels @ whiten(axes32).T
    tangents = whiten(rotation.transpose(0, 2, 1).astype(np.float32))
    tangent_projection = np.einsum("pd,jkd->pjk", whitened_pixels, tangents)
    scales = weight[:, None] * projection**2
    quaternions = weight[:, None] * np.einsum("pk,pjk->pj", projection, tangent_projection)
    return np.column_stack([scales, quaternions]).sum(axis=0)


def probe(capture, weights, checkpoint, identity, row):
    _, tensors = practical_checkpoint.load(checkpoint, identity)
    with np.load(capture, allow_pickle=False) as geometry, np.load(weights, allow_pickle=False) as saved:
        mean, scales, q = (tensors["parameter_" + field][row].astype(float)
                           for field in ("means", "scales", "quaternions"))
        axes, rotation = projected_axes(mean, scales, q, geometry["W2C"].astype(float),
                                        geometry["intrinsics"][:2].astype(float))
        width = geometry["rgb"].shape[1]
        indices = saved["pixels"]
        pixels = np.column_stack([indices % width, indices // width]).astype(float) - geometry["means"][row]
        for case in ("loss", "arbitrary_signed"):
            weight = saved[case + "_weights"]
            per_pixel = np.array([shape_vjp(p[None], w[None], axes, rotation)
                                  for p, w in zip(pixels, weight)])
            expected = per_pixel.sum(axis=0)
            allowed = 2e-12 + 4e-4*np.abs(per_pixel).sum(axis=0)
            delta = np.abs(direct(pixels, weight, axes, rotation) - expected)
            scaled = delta / allowed
            print(f"{case}: max error {delta.max():.4g}, max normalized error {scaled.max():.4g}")
            assert scaled.max() <= 1
    # This test begins with CPU-assembled geometric factors, then emulates
    # factor rounding and contraction. Actual native assembly remains separate.


def main():
    parser = argparse.ArgumentParser()
    for name in ("capture", "weights", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("identity")
    parser.add_argument("row", type=int)
    args = parser.parse_args()
    for name in ("capture", "weights", "checkpoint"):
        print(name, sha256(getattr(args, name).read_bytes()).hexdigest())
    probe(args.capture, args.weights, args.checkpoint, args.identity, args.row)


if __name__ == "__main__":
    main()
