#!/usr/bin/env python3
"""Live HTTP verification against a running API server.

Used by ``run_checks.sh`` after launching uvicorn and by the Docker Compose
walkthrough (``BASE_URL=http://localhost:8000 python scripts/live_check.py``).

Checks, over real HTTP/JSON:
  1. health + config;
  2. cross-block sample alignment vs an independent full-batch PyTorch
     reference built from the server's OWN fixed initial weights, for
     score_cap in {1, 2, 8} (cap=1 cannot hold one row);
  3. whole-step rollback: the missing-positive sample is rejected with
     MISSING_POSITIVE (HTTP 422) and the live weights/step counter are
     byte-for-byte unchanged;
  4. a successful step applies exactly ``W <- W0 - lr * grad`` jointly to
     both towers and the state endpoint reflects the new weights.

Exit code non-zero on any failure.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import requests
import torch

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TOL = 1e-6


def load(name: str) -> dict:
    data = json.loads((ROOT / "samples" / name).read_text(encoding="utf-8"))
    data.pop("_comment", None)
    return data


def reference(sample: dict, w_img: list, w_txt: list) -> dict:
    x = torch.tensor(sample["image_features"], dtype=torch.float64)
    y = torch.tensor(sample["text_features"], dtype=torch.float64)
    wi = torch.tensor(w_img, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_txt, dtype=torch.float64, requires_grad=True)
    s = (x @ wi.t()) @ (y @ wt.t()).t()
    m, n = s.shape
    mask = torch.tensor(
        [[sample["text_ids"][j] == sample["image_ids"][i] for j in range(n)]
         for i in range(m)],
        dtype=torch.bool,
    )
    li = (torch.logsumexp(s, 1)
          - torch.logsumexp(s.masked_fill(~mask, float("-inf")), 1)).mean()
    lt = (torch.logsumexp(s, 0)
          - torch.logsumexp(s.masked_fill(~mask, float("-inf")), 0)).mean()
    loss = 0.5 * (li + lt)
    loss.backward()
    return {"loss": float(loss), "gi": wi.grad, "gt": wt.grad}


def mdiff_list(a: list, b: torch.Tensor) -> float:
    return float((torch.tensor(a, dtype=torch.float64) - b).abs().max())


def main() -> int:
    failures: list[str] = []
    print(f"[live_check] BASE_URL={BASE_URL}")

    try:
        health = requests.get(f"{BASE_URL}/health", timeout=10)
        health.raise_for_status()
        print("[health]", health.json())
    except Exception as exc:  # noqa: BLE001
        print(f"[FATAL] cannot reach server: {exc}")
        return 2

    cross = load("cross_block_request.json")
    missing = load("missing_positive_request.json")

    requests.post(f"{BASE_URL}/v1/reset", timeout=30).raise_for_status()
    init = requests.get(f"{BASE_URL}/v1/initial-weights", timeout=30).json()
    w0_img = init["weights"]["image_weight"]
    w0_txt = init["weights"]["text_weight"]
    ref = reference(cross, w0_img, w0_txt)
    print(f"[reference] loss={ref['loss']:.12f} "
          f"max|g_img|={ref['gi'].abs().max():.3e} max|g_txt|={ref['gt'].abs().max():.3e}")

    # ---- 1) chunked alignment over HTTP ----------------------------------
    print("\n[alignment over HTTP] cap   d_loss      d_grad_img  d_grad_txt  verdict")
    for cap in (1, 2, 8):
        body = dict(cross)
        body["score_cap"] = cap
        body["learning_rate"] = 0.0
        r = requests.post(f"{BASE_URL}/v1/train/step", json=body, timeout=120)
        if r.status_code != 200:
            failures.append(f"cap={cap} HTTP {r.status_code}: {r.text[:200]}")
            print(f"  cap={cap:<3} HTTP {r.status_code}")
            continue
        out = r.json()
        d_loss = abs(out["loss"] - ref["loss"])
        d_gi = mdiff_list(out["image_tower"]["weight_grad"], ref["gi"])
        d_gt = mdiff_list(out["text_tower"]["weight_grad"], ref["gt"])
        ok = d_loss <= TOL and d_gi <= TOL and d_gt <= TOL
        if not ok:
            failures.append(f"cap={cap} alignment diffs {d_loss},{d_gi},{d_gt}")
        print(f"  cap={cap:<3} {d_loss:.3e}  {d_gi:.3e}  {d_gt:.3e}  "
              f"{'PASS' if ok else 'FAIL'} (tiles={out['tile_count']})")

    # lr=0 must not mutate weights.
    state_after_align = requests.get(f"{BASE_URL}/v1/state", timeout=30).json()
    if state_after_align["weights"]["image_weight"] != w0_img or \
       state_after_align["weights"]["text_weight"] != w0_txt:
        failures.append("lr=0 calls mutated the weights")
        print("  [FAIL] lr=0 calls mutated weights")
    else:
        print("[ok] learning_rate=0 alignment calls left weights unchanged")

    # ---- 2) whole-step rollback ------------------------------------------
    before = requests.get(f"{BASE_URL}/v1/state", timeout=30).json()
    rb = requests.post(f"{BASE_URL}/v1/train/step", json=missing, timeout=60)
    print(f"\n[rollback] missing-positive POST -> HTTP {rb.status_code}")
    if rb.status_code != 422:
        failures.append(f"rollback expected 422, got {rb.status_code}: {rb.text[:200]}")
    else:
        err = rb.json().get("error", {})
        print("  error code:", err.get("code"), "| details:",
              [(d.get("side"), d.get("artifact_id")) for d in err.get("details", [])])
        if err.get("code") != "MISSING_POSITIVE":
            failures.append("rollback error code is not MISSING_POSITIVE")
    after = requests.get(f"{BASE_URL}/v1/state", timeout=30).json()
    # Rejection must neither change weights nor advance the step counter.
    if after["weights"] == before["weights"] and after["step_count"] == before["step_count"]:
        print(f"[ok] weights and step_count={after['step_count']} unchanged after "
              "rejected step (whole-step rollback)")
    else:
        failures.append("weights/step changed after missing-positive rejection")
        print("  [FAIL] weights/step changed after rejection")

    # ---- 3) one real joint SGD step from the current (original) weights --
    pre_sgd = requests.get(f"{BASE_URL}/v1/state", timeout=30).json()
    w_prev_img = pre_sgd["weights"]["image_weight"]
    w_prev_txt = pre_sgd["weights"]["text_weight"]
    if w_prev_img != w0_img or w_prev_txt != w0_txt:
        failures.append("weights before SGD differ from the fixed initial weights")
    lr = 0.05
    body = dict(cross)
    body["score_cap"] = 2
    body["learning_rate"] = lr
    r = requests.post(f"{BASE_URL}/v1/train/step", json=body, timeout=120)
    if r.status_code != 200:
        failures.append(f"SGD step HTTP {r.status_code}: {r.text[:200]}")
        print(f"[sgd] HTTP {r.status_code} {r.text[:300]}")
    else:
        out = r.json()
        gi = torch.tensor(out["image_tower"]["weight_grad"], dtype=torch.float64)
        gt = torch.tensor(out["text_tower"]["weight_grad"], dtype=torch.float64)
        wp_i = torch.tensor(w_prev_img, dtype=torch.float64)
        wp_t = torch.tensor(w_prev_txt, dtype=torch.float64)
        d_wi = (torch.tensor(out["weights_after_update"]["image_weight"], dtype=torch.float64)
                - (wp_i - lr * gi)).abs().max().item()
        d_wt = (torch.tensor(out["weights_after_update"]["text_weight"], dtype=torch.float64)
                - (wp_t - lr * gt)).abs().max().item()
        state = requests.get(f"{BASE_URL}/v1/state", timeout=30).json()
        d_si = mdiff_list(state["weights"]["image_weight"], wp_i - lr * gi)
        d_st = mdiff_list(state["weights"]["text_weight"], wp_t - lr * gt)
        expected_steps = pre_sgd["step_count"] + 1
        print(f"\n[sgd] response step={out['step']} state step_count={state['step_count']} "
              f"(expected {expected_steps}) lr={out['learning_rate']} "
              f"loss={out['loss']:.10f} cap={out['score_cap']} tiles={out['tile_count']}")
        print(f"  |W_img-(W_prev-lr*g)|={d_wi:.3e}  |W_txt-(W_prev-lr*g)|={d_wt:.3e}")
        print(f"  /v1/state matches: d_img={d_si:.3e} d_txt={d_st:.3e}")
        if max(d_wi, d_wt, d_si, d_st) > 1e-12 or state["step_count"] != expected_steps \
                or out["step"] != expected_steps:
            failures.append("SGD update/state mismatch")
        else:
            print("[ok] both towers updated together with the returned gradient pair")

    print("\nLIVE CHECK RESULT:",
          "ALL CHECKS PASSED" if not failures else f"FAILURES: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
