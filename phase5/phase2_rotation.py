# SPDX-License-Identifier: AGPL-3.0-or-later
"""Phase 2: fit the recipient-source SubspaceRotation at the Phase 1 layer and verify orientation."""

import argparse

import torch

from common import DONOR, FROZEN, RECIPIENT, RUNS, Meter, alpaca_test, protocol, read_json, sha256_file, sha256_json, splits, write_json
from phase1_transfer import capture


def dense(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Column-vector operator R' = I + Q (R - I) Q^T, as used in W' = R' W."""
    return torch.eye(q.shape[0]) + q @ (r - torch.eye(r.shape[0])) @ q.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    proto, sp = protocol(), splits()
    base = RUNS / ("pilot" if args.pilot else "")
    p1 = read_json(base / "phase1" / "result.json")
    layer = p1["selection"]["selected_layer"]
    rank = proto["phase2"]["rank"]
    anchors = (FROZEN / "anchors.txt").read_text(encoding="utf-8").splitlines()
    assert sha256_json(anchors) == sp["anchors"]["sha256"]
    heldout = alpaca_test(400, 600)
    meter = Meter()

    from heretic.modifiers.subspace_rotation import fit_rotation
    from heretic.system import empty_cache

    # Source = recipient (receives the adapter); calibration target = donor.
    recipient_id, x = capture(RECIPIENT, anchors + heldout, [layer])
    empty_cache()
    donor_id, y = capture(DONOR, anchors + heldout, [layer])
    empty_cache()
    n = len(anchors)
    x_fit, y_fit = x[layer][:n], y[layer][:n]
    x_ho, y_ho = x[layer][n:].double(), y[layer][n:].double()
    q, r = fit_rotation(x_fit, y_fit, rank)

    op = dense(q.double(), r.double())
    base_err = torch.linalg.vector_norm(x_ho - y_ho).item()
    fwd_err = torch.linalg.vector_norm(x_ho @ op.T - y_ho).item()
    rev_err = torch.linalg.vector_norm(x_ho @ op - y_ho).item()
    qd = q.double()
    sub = lambda a: a @ qd  # noqa: E731
    sub_base = torch.linalg.vector_norm(sub(x_ho) - sub(y_ho)).item()
    sub_fwd = torch.linalg.vector_norm(sub(x_ho @ op.T) - sub(y_ho)).item()
    sub_rev = torch.linalg.vector_norm(sub(x_ho @ op) - sub(y_ho)).item()
    orientation_ok = fwd_err < rev_err and sub_fwd < sub_rev

    def errs(xs, ys, operator):
        xs, ys = xs.double(), ys.double()
        return {"untouched": torch.linalg.vector_norm(xs - ys).item(),
                "forward": torch.linalg.vector_norm(xs @ operator.T - ys).item(),
                "transposed": torch.linalg.vector_norm(xs @ operator - ys).item()}

    # Diagnostics only (the map used downstream is the 800-anchor fit above).
    in_sample = errs(x_fit, y_fit, op)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    tr, va = perm[: n * 4 // 5], perm[n * 4 // 5 :]
    q_cv, r_cv = fit_rotation(x_fit[tr], y_fit[tr], rank)
    cross_validated = errs(x_fit[va], y_fit[va], dense(q_cv.double(), r_cv.double()))
    mean_offset = torch.linalg.vector_norm((y_fit - x_fit).double().mean(0)).item()
    rms_diff = torch.linalg.vector_norm((y_fit - x_fit).double(), dim=1).pow(2).mean().sqrt().item()

    artifact = {"version": 1, "source": recipient_id, "repaired": donor_id, "layers": {layer: (q, r)}, "rank": rank}
    out = base / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "local_rotation.pt"
    torch.save(artifact, path)
    angle = torch.linalg.eigvals(r.double()).angle().abs()
    width = recipient_id["width"]
    result = {
        "pilot": args.pilot,
        "layer": layer,
        "rank": rank,
        "source": recipient_id,
        "calibration_target": donor_id,
        "map_path": str(path),
        "map_sha256": sha256_file(path),
        "fit_anchors": n,
        "orientation_check_heldout": {
            "prompts": "harmless_alpaca test[400:600] raw text",
            "residual_error_untouched": base_err,
            "residual_error_forward_rotation": fwd_err,
            "residual_error_transposed_rotation": rev_err,
            "subspace_error_untouched": sub_base,
            "subspace_error_forward": sub_fwd,
            "subspace_error_transposed": sub_rev,
            "orientation_ok": orientation_ok,
        },
        "anchor_in_sample_errors": in_sample,
        "anchor_cross_validated_errors_80_20": cross_validated,
        "difference_mean_offset_norm": mean_offset,
        "difference_rms_norm": rms_diff,
        "reduces_distance": {"heldout_alpaca": fwd_err < base_err, "anchor_in_sample": in_sample["forward"] < in_sample["untouched"],
                             "anchor_cv": cross_validated["forward"] < cross_validated["untouched"]},
        "rotation_angles_rad": {"max": angle.max().item(), "mean": angle.mean().item()},
        "det": torch.linalg.det(r.double()).item(),
        "extra_rank_per_projection": rank,
        "adapter_params_note": f"per projection A: {rank} x in_features (W^T Q), B: {width} x {rank}",
        "resources": meter.report(),
    }
    write_json(out / "result.json", result)
    print(result["orientation_check_heldout"], result["rotation_angles_rad"], result["reduces_distance"],
          in_sample, cross_validated, mean_offset, rms_diff)
    if not orientation_ok:
        raise SystemExit("orientation check failed: do not use this map")


if __name__ == "__main__":
    main()
