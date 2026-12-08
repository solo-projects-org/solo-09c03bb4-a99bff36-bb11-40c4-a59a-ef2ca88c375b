#!/usr/bin/env python3
"""Full-batch alignment check for the chunked training endpoint.

For the committed cross-block sample (6 images / 8 texts, 16 same-number
positive pairs) this script:

  1. starts the real FastAPI app in-process via Starlette TestClient;
  2. fetches the fixed initial projection matrices;
  3. computes an *independent* textbook full-batch reference with one full
     M x N score matrix, plain softmax/log-sum-exp and autograd (float64);
  4. calls ``POST /v1/train/step`` for many ``score_cap`` values -- including
     cap=1 and caps smaller than one row -- with ``learning_rate=0`` so the
     fixed weights stay identical across calls;
  5. compares loss and both tower parameter gradients against the reference;
     the requirement is max abs diff <= 1e-6 for each of the three quantities;
  6. verifies one real SGD step against ``W - lr * grad``.

Exit code is non-zero if any tolerance is violated.  Run:
    PYTHONPATH=. /tmp/venv/bin/python scripts/align_check.py
(or simply ``python scripts/align_check.py`` with the deps installed.)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

TOL = 1e-6
SAMPLE_PATH = ROOT / "samples" / "cross_block_request.json"

CAPS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 48]


def load_sample() -> dict:
    data = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    data.pop("_comment", None)
    return data


def full_batch_reference(sample: dict, w_img: list, w_txt: list):
    """Independent straightforward full-matrix implementation."""
    x = torch.tensor(sample["image_features"], dtype=torch.float64)
    y = torch.tensor(sample["text_features"], dtype=torch.float64)
    wi = torch.tensor(w_img, dtype=torch.float64, requires_grad=True)  # (D, Fi)
    wt = torch.tensor(w_txt, dtype=torch.float64, requires_grad=True)  # (D, Ft)

    p = x @ wi.t()  # (M, D)
    q = y @ wt.t()  # (N, D)
    s = p @ q.t()   # (M, N)  full pairwise matrix

    image_ids = sample["image_ids"]
    text_ids = sample["text_ids"]
    m, n = s.shape

    pos_i2t = torch.tensor(
        [[text_ids[j] == image_ids[i] for j in range(n)] for i in range(m)],
        dtype=torch.bool,
    )
    # The same M x N pair mask is used for both directions; the text->image
    # reduction runs over columns (dim=0) of this very matrix.
    pos_t2i = pos_i2t

    # image -> text: full-candidate softmax, sum of positive probs, -log
    log_z_i = torch.logsumexp(s, dim=1)
    log_p_i = torch.logsumexp(s.masked_fill(~pos_i2t, float("-inf")), dim=1)
    loss_i2t = (log_z_i - log_p_i).mean()

    # text -> image
    log_z_j = torch.logsumexp(s, dim=0)
    log_p_j = torch.logsumexp(s.masked_fill(~pos_t2i, float("-inf")), dim=0)
    loss_t2i = (log_z_j - log_p_j).mean()

    loss = 0.5 * (loss_i2t + loss_t2i)
    loss.backward()
    return {
        "loss": float(loss.item()),
        "loss_i2t": float(loss_i2t.item()),
        "loss_t2i": float(loss_t2i.item()),
        "image_grad": wi.grad.detach().clone(),
        "text_grad": wt.grad.detach().clone(),
    }


def max_abs_diff(a: list, b: torch.Tensor) -> float:
    ta = torch.tensor(a, dtype=torch.float64)
    return float((ta - b).abs().max().item())


def main() -> int:
    sample = load_sample()
    app = create_app()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200, health.text
    print(f"[health] {health.json()}")

    init = client.get("/v1/initial-weights").json()
    w_img0 = init["weights"]["image_weight"]
    w_txt0 = init["weights"]["text_weight"]
    cfg = client.get("/v1/config").json()
    print(f"[config] seed={cfg['fixed_init_seed']} scale={cfg['init_scale']} "
          f"dims=({cfg['image_feature_dim']},{cfg['text_feature_dim']}) "
          f"embed={cfg['embed_dim']} torch={cfg['torch_version']}")

    ref = full_batch_reference(sample, w_img0, w_txt0)
    print(f"[reference full-batch] loss={ref['loss']:.12f} "
          f"i2t={ref['loss_i2t']:.12f} t2i={ref['loss_t2i']:.12f}")
    print(f"[reference grad max|g|] img={ref['image_grad'].abs().max():.6e} "
          f"txt={ref['text_grad'].abs().max():.6e}")

    print("\ncap  tiles  d_loss      d_i2t       d_t2i       "
          "d_grad_img   d_grad_txt   verdict")
    worst = {"loss": 0.0, "gimg": 0.0, "gtxt": 0.0}
    failed = False

    for cap in CAPS:
        body = dict(sample)
        body["score_cap"] = cap
        body["learning_rate"] = 0.0
        r = client.post("/v1/train/step", json=body)
        if r.status_code != 200:
            print(f"cap={cap:>3} HTTP {r.status_code}: {r.text[:300]}")
            failed = True
            continue
        out = r.json()
        d_loss = abs(out["loss"] - ref["loss"])
        d_i2t = abs(out["loss_image_to_text"] - ref["loss_i2t"])
        d_t2i = abs(out["loss_text_to_image"] - ref["loss_t2i"])
        d_gi = max_abs_diff(out["image_tower"]["weight_grad"], ref["image_grad"])
        d_gt = max_abs_diff(out["text_tower"]["weight_grad"], ref["text_grad"])
        worst["loss"] = max(worst["loss"], d_loss)
        worst["gimg"] = max(worst["gimg"], d_gi)
        worst["gtxt"] = max(worst["gtxt"], d_gt)
        ok = d_loss <= TOL and d_gi <= TOL and d_gt <= TOL
        failed |= not ok
        print(
            f"{cap:>3}  {out['tile_count']:>5}  {d_loss:.3e}  {d_i2t:.3e}  "
            f"{d_t2i:.3e}  {d_gi:.3e}  {d_gt:.3e}  {'PASS' if ok else 'FAIL'}"
        )

    print("\n=== worst max abs diff over all caps "
          f"(threshold {TOL:g}) ===")
    print(f"  loss           : {worst['loss']:.6e}  -> {'PASS' if worst['loss'] <= TOL else 'FAIL'}")
    print(f"  image grad     : {worst['gimg']:.6e}  -> {'PASS' if worst['gimg'] <= TOL else 'FAIL'}")
    print(f"  text grad      : {worst['gtxt']:.6e}  -> {'PASS' if worst['gtxt'] <= TOL else 'FAIL'}")

    # ---- real SGD update check on a freshly reset state -------------------
    client.post("/v1/reset")
    lr = 0.07
    body = dict(sample)
    body["score_cap"] = 2
    body["learning_rate"] = lr
    r = client.post("/v1/train/step", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["sgd_applied"] is True and out["learning_rate"] == lr
    wi0 = torch.tensor(w_img0, dtype=torch.float64)
    wt0 = torch.tensor(w_txt0, dtype=torch.float64)
    gi = torch.tensor(out["image_tower"]["weight_grad"], dtype=torch.float64)
    gt = torch.tensor(out["text_tower"]["weight_grad"], dtype=torch.float64)
    exp_wi = wi0 - lr * gi
    exp_wt = wt0 - lr * gt
    d_wi = max_abs_diff(out["weights_after_update"]["image_weight"], exp_wi)
    d_wt = max_abs_diff(out["weights_after_update"]["text_weight"], exp_wt)
    state = client.get("/v1/state").json()
    d_state_i = max_abs_diff(state["weights"]["image_weight"], exp_wi)
    d_state_t = max_abs_diff(state["weights"]["text_weight"], exp_wt)
    print("\n=== joint SGD update check (lr=%s, cap=2) ===" % lr)
    print(f"  |W_img_after - (W0 - lr*g)| max = {d_wi:.3e}")
    print(f"  |W_txt_after - (W0 - lr*g)| max = {d_wt:.3e}")
    print(f"  GET /v1/state matches post-step weights: "
          f"d_img={d_state_i:.3e} d_txt={d_state_t:.3e}")
    sgd_ok = d_wi < 1e-12 and d_wt < 1e-12 and d_state_i < 1e-12 and d_state_t < 1e-12
    print(f"  SGD update: {'PASS' if sgd_ok else 'FAIL'}")
    failed |= not sgd_ok

    print("\nALIGNMENT RESULT:", "ALL CHECKS PASSED" if not failed else "FAILURES PRESENT")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
