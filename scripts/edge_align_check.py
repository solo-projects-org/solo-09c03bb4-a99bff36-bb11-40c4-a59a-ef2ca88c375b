#!/usr/bin/env python3
"""Edge-case full-batch alignment for the two required small samples.

The task mandates two whole-batch comparisons (max abs diff <= 1e-6 for the
two directional losses, the merged loss and both tower gradients):

  * ``edge_gap800_request.json``   -- negatives sit 800 points above positives;
  * ``edge_tied_2p55_request.json`` -- every pairwise score is tied at ~2**55.

For each sample the script calls the real FastAPI app (in-process
TestClient) at several ``score_cap`` values including ``cap=1`` and compares
against an *independent* textbook full-matrix reference.  The reference uses
the same numerically safe max-shift softmax a careful full-batch
implementation would choose (per-row/column max subtraction, mask applied
before the exponential), because naive ``exp(s - logsumexp(s))`` itself fails
on exactly these inputs -- that failure mode is the bug under test.

It additionally verifies the update-overflow request is rejected with HTTP
422 ``NON_FINITE_COMPUTATION`` while weights and the step counter stay put,
and that the next normal batch is identical to one issued without the failed
request ever having happened.

Run:
    PYTHONPATH=. python scripts/edge_align_check.py
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

TOL = 1e-6
CAPS = [1, 2, 3, 4, 16]
LOG2 = math.log(2.0)


def load_sample(name: str) -> dict:
    data = json.loads((ROOT / "samples" / name).read_text(encoding="utf-8"))
    data.pop("_comment", None)
    return data


def stable_full_batch_reference(sample: dict, w_img: list, w_txt: list) -> dict:
    """Independent full-matrix reference with max-shift stable softmax.

    Losses are evaluated without autograd (autograd itself would back-propagate
    through the ``-inf`` masked maxima and create NaN on the 800-gap case); the
    score gradients are then formed from the explicit analytic formula using
    only finite max-shift exponentials, and chained onto the two weights by
    hand.
    """
    x = torch.tensor(sample["image_features"], dtype=torch.float64)
    y = torch.tensor(sample["text_features"], dtype=torch.float64)
    wi = torch.tensor(w_img, dtype=torch.float64)
    wt = torch.tensor(w_txt, dtype=torch.float64)
    m = x.shape[0]
    n = y.shape[0]
    mask = torch.tensor(
        [[sample["text_ids"][j] == sample["image_ids"][i] for j in range(n)]
         for i in range(m)],
        dtype=torch.bool,
    )

    with torch.no_grad():
        p = x @ wi.t()
        q = y @ wt.t()
        s = p @ q.t()

        def line_stats(mat: torch.Tensor, positive: torch.Tensor, dim: int):
            line_max = mat.max(dim=dim, keepdim=True).values
            full_sum = torch.exp(mat - line_max).sum(dim=dim)
            masked = torch.where(positive, mat, torch.full_like(mat, float("-inf")))
            pos_max = masked.max(dim=dim, keepdim=True).values
            pos_safe = torch.where(
                torch.isfinite(pos_max), pos_max, torch.zeros_like(pos_max)
            )
            pos_sum = torch.where(
                positive, torch.exp(mat - pos_safe), torch.zeros_like(mat)
            ).sum(dim=dim)
            nll = (
                torch.log(full_sum)
                - torch.log(pos_sum)
                + (line_max.squeeze(dim) - pos_max.squeeze(dim))
            )
            return line_max, full_sum, pos_max, pos_sum, nll

        (row_max, row_sum, rp_max, rp_sum, nll_i2t) = line_stats(s, mask, dim=1)
        (col_max, col_sum, cp_max, cp_sum, nll_t2i) = line_stats(s, mask, dim=0)
        loss_i2t = float(nll_i2t.mean().item())
        loss_t2i = float(nll_t2i.mean().item())
        loss = 0.5 * (loss_i2t + loss_t2i)

        # Analytic dL/dS, each softmax built via the line maximum.
        soft_row = torch.exp(s - row_max) / row_sum
        soft_col = torch.exp(s - col_max) / col_sum
        q_row = torch.where(
            mask, torch.exp(s - rp_max) / rp_sum, torch.zeros_like(s)
        )
        q_col = torch.where(
            mask, torch.exp(s - cp_max) / cp_sum, torch.zeros_like(s)
        )
        g_s = 0.5 * (
            (1.0 / m) * (soft_row - q_row)
            + (1.0 / n) * (soft_col - q_col)
        )
        # Chain rule of the two linear projections.
        # Chain rule of the two linear projections:
        # S = P Q^T, P = X W_i^T, Q = Y W_t^T.
        g_wi = (g_s @ q).t() @ x   # (D, Fi)
        g_wt = (g_s.t() @ p).t() @ y
        assert torch.isfinite(g_wi).all() and torch.isfinite(g_wt).all()

    return {
        "loss": loss,
        "loss_i2t": loss_i2t,
        "loss_t2i": loss_t2i,
        "image_grad": g_wi,
        "text_grad": g_wt,
    }


def max_abs_list_vs_tensor(a: list, b: torch.Tensor) -> float:
    return float((torch.tensor(a, dtype=torch.float64) - b).abs().max().item())


def check_sample(client: TestClient, name: str, init_weights: dict) -> list[str]:
    failures: list[str] = []
    sample = load_sample(name)
    ref = stable_full_batch_reference(
        sample, init_weights["image_weight"], init_weights["text_weight"]
    )
    print(f"\n=== {name} ===")
    print(f"[reference] loss={ref['loss']:.12f} i2t={ref['loss_i2t']:.12f} "
          f"t2i={ref['loss_t2i']:.12f}")
    print(f"            max|g_img|={ref['image_grad'].abs().max():.3e} "
          f"max|g_txt|={ref['text_grad'].abs().max():.3e}")
    print("cap  tiles  d_loss       d_i2t        d_t2i        "
          "d_grad_img   d_grad_txt   verdict")

    worst = {"loss": 0.0, "i2t": 0.0, "t2i": 0.0, "gi": 0.0, "gt": 0.0}
    for cap in CAPS:
        body = copy.deepcopy(sample)
        body["score_cap"] = cap
        body["learning_rate"] = 0.0
        r = client.post("/v1/train/step", json=body)
        if r.status_code != 200:
            failures.append(f"{name} cap={cap} -> HTTP {r.status_code}: {r.text[:200]}")
            print(f"{cap:>3}  HTTP {r.status_code}: {r.text[:120]}")
            continue
        out = r.json()
        d_loss = abs(out["loss"] - ref["loss"])
        d_i2t = abs(out["loss_image_to_text"] - ref["loss_i2t"])
        d_t2i = abs(out["loss_text_to_image"] - ref["loss_t2i"])
        d_gi = max_abs_list_vs_tensor(out["image_tower"]["weight_grad"], ref["image_grad"])
        d_gt = max_abs_list_vs_tensor(out["text_tower"]["weight_grad"], ref["text_grad"])
        for key, val in (("loss", d_loss), ("i2t", d_i2t), ("t2i", d_t2i),
                         ("gi", d_gi), ("gt", d_gt)):
            worst[key] = max(worst[key], val)
        ok = max(d_loss, d_i2t, d_t2i, d_gi, d_gt) <= TOL
        if not ok:
            failures.append(f"{name} cap={cap} diffs "
                            f"{d_loss:.2e},{d_i2t:.2e},{d_t2i:.2e},{d_gi:.2e},{d_gt:.2e}")
        print(f"{cap:>3}  {out['tile_count']:>5}  {d_loss:.3e}  {d_i2t:.3e}  "
              f"{d_t2i:.3e}  {d_gi:.3e}  {d_gt:.3e}  {'PASS' if ok else 'FAIL'}")

    print(f"[worst] loss={worst['loss']:.3e} i2t={worst['i2t']:.3e} "
          f"t2i={worst['t2i']:.3e} g_img={worst['gi']:.3e} g_txt={worst['gt']:.3e} "
          f"(threshold {TOL:g})")
    return failures, worst


def check_rollback_and_continuation(client: TestClient) -> list[str]:
    failures: list[str] = []
    print("\n=== update-overflow rejection + next-batch equivalence ===")
    overflow = load_sample("edge_update_overflow_request.json")
    normal = load_sample("cross_block_request.json")
    normal["learning_rate"] = 0.05
    normal["score_cap"] = 2

    before = client.get("/v1/state").json()
    r = client.post("/v1/train/step", json=overflow)
    print(f"overflow POST -> HTTP {r.status_code}")
    if r.status_code != 422:
        failures.append(f"overflow expected 422, got {r.status_code}: {r.text[:200]}")
    else:
        code = r.json()["error"]["code"]
        print("  error code:", code, "| message:", r.json()["error"]["message"][:110])
        if code != "NON_FINITE_COMPUTATION":
            failures.append(f"overflow error code {code} != NON_FINITE_COMPUTATION")
    after = client.get("/v1/state").json()
    if after["weights"] != before["weights"] or after["step_count"] != before["step_count"]:
        failures.append("overflow step mutated weights or step counter")
        print("  [FAIL] state changed after rejected overflow step")
    else:
        print(f"  [ok] weights and step_count={after['step_count']} unchanged")

    # Next normal batch must equal a run that never saw the failed request:
    # a freshly reset state receiving the same normal batch.
    r_after = client.post("/v1/train/step", json=copy.deepcopy(normal))
    r_clean_base = client.post("/v1/reset")
    assert r_after.status_code == 200, r_after.text
    assert r_clean_base.status_code == 200
    out_after = r_after.json()
    out_clean = client.post("/v1/train/step", json=copy.deepcopy(normal)).json()
    same = (
        out_after["loss"] == out_clean["loss"]
        and out_after["weights_after_update"] == out_clean["weights_after_update"]
        and out_after["image_tower"]["weight_grad"] == out_clean["image_tower"]["weight_grad"]
        and out_after["text_tower"]["weight_grad"] == out_clean["text_tower"]["weight_grad"]
    )
    print(f"  next normal batch loss={out_after['loss']:.12f} "
          f"step={out_after['step']}; clean-run loss={out_clean['loss']:.12f} "
          f"step={out_clean['step']}")
    if not same:
        failures.append("batch after a rejected overflow request differs from a clean run")
        print("  [FAIL] next-batch equivalence")
    else:
        print("  [ok] next normal batch is identical to a clean run")
    return failures


def main() -> int:
    app = create_app()
    client = TestClient(app)
    client.post("/v1/reset")
    init = client.get("/v1/initial-weights").json()["weights"]

    all_failures: list[str] = []
    for name in ("edge_gap800_request.json", "edge_tied_2p55_request.json"):
        failures, worst = check_sample(client, name, init)
        all_failures.extend(failures)
        client.post("/v1/reset")  # lr=0 anyway, but keep state pristine

    # Sanity anchors for the two analytically known answers.
    gap = load_sample("edge_gap800_request.json")
    gap["score_cap"] = 1
    gap["learning_rate"] = 0.0
    gap_out = client.post("/v1/train/step", json=gap).json()
    tied = load_sample("edge_tied_2p55_request.json")
    tied["score_cap"] = 1
    tied["learning_rate"] = 0.0
    tied_out = client.post("/v1/train/step", json=tied).json()
    print("\n=== analytical anchors (cap=1) ===")
    print(f"gap-800: loss={gap_out['loss']:.12f} (expect 800), "
          f"i2t={gap_out['loss_image_to_text']:.12f}, t2i={gap_out['loss_text_to_image']:.12f}")
    print(f"tied 2^55: loss={tied_out['loss']:.16f} (expect log2={LOG2:.16f})")
    if abs(gap_out["loss"] - 800.0) > TOL:
        all_failures.append("gap-800 anchor loss != 800")
    if abs(tied_out["loss"] - LOG2) > TOL:
        all_failures.append("tied-2^55 anchor loss != log(2)")

    all_failures.extend(check_rollback_and_continuation(client))

    print("\nEDGE ALIGN RESULT:",
          "ALL CHECKS PASSED" if not all_failures else f"FAILURES: {all_failures}")
    return 1 if all_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
