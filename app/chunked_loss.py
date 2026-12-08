"""Memory-bounded chunked bidirectional softmax loss.

The pairwise score matrix is ``S = P @ Q.T`` with shape ``(M, N)`` where
``P`` are projected image features ``(M, D)`` and ``Q`` projected text
features ``(N, D)``.

A request supplies ``score_cap``: the maximum number of pairwise scores that
may be *simultaneously* materialised.  The matrix is partitioned into
contiguous rectangular tiles whose element count is always ``<= score_cap``.
The same tiling is replayed in the custom autograd backward (tile scores are
recomputed), so neither forward nor backward ever allocates the full
``M x N`` matrix -- and not even one full row when ``score_cap < N``.

Loss definition (all arithmetic float64 on CPU)::

    PosT(i) = {j : text_id[j] == image_id[i]}      (all same-number texts)
    PosI(j) = {i : image_id[i] == text_id[j]}      (all same-number images)

    L_i2t = mean_i [ log sum_j exp(s_ij)
                     - log sum_{j in PosT(i)} exp(s_ij) ]
    L_t2i = mean_j [ log sum_i exp(s_ij)
                     - log sum_{i in PosI(j)} exp(s_ij) ]
    L     = 0.5 * (L_i2t + L_t2i)

i.e. each direction applies a full-candidate softmax, takes the negative log
of the *sum of positive probabilities* per row/column, averages per side and
merges the two means with equal weight.

Numerical stability (this is the whole reason the kernel looks the way it
does).  Naive ``exp(s - logsumexp(s))`` style formulations break in two ways
on legal float64 inputs:

* **Huge tied scores** (e.g. every ``s_ij == 2**55``): the log-sum-exp and
  the positive log-sum-exp both round to the same float, so subtracting them
  cancels the true ``log(#candidates)`` contribution to zero and the loss
  silently becomes 0.  Likewise ``exp(s_ij - lse)`` rounds to 1 for *every*
  entry instead of ``1/#candidates``, producing enormous bogus gradients.
* **Huge score gaps** (e.g. a negative 800 points above a positive):
  ``exp(s_ij - lse_tile)`` overflows to ``+inf`` on tiles that do not contain
  the row/column maximum, and ``inf * 0`` (from the positive mask) is NaN.
  NaN gradients then poison the tower weights and every later batch.

Both pass below therefore use the **max-shift** form exclusively.  Every
exponential is ``exp(s - line_max)`` with ``line_max`` the running maximum of
that exact row/column, so every exponent is ``<= 0``: no overflow is possible,
and the softmax denominator ``sum exp(s - max)`` always contains the
``exp(0) = 1`` term of the maximiser instead of subtracting two huge rounded
log-sum-exps.  Positive distributions are built with
``mask * exp(s - positive_line_max)`` (the mask is applied *before* the
exponential, never as ``inf * 0`` afterwards).  The analytic backward is::

    dL/ds_ij = 0.5 * ( 1/M * (softmax_row(s_i)_j - qT_ij)
                     + 1/N * (softmax_col(s_j)_i - qI_ij) )

where ``qT_ij = 1[j in PosT(i)] exp(s_ij) / sum_{k in PosT(i)} exp(s_ik)``
and symmetrically for columns.  Gradients wrt ``P`` and ``Q`` are accumulated
tile by tile with small matmuls, so the pairwise-gradient matrix is never
materialised either.
"""

from __future__ import annotations

from typing import Iterator, Sequence

import torch

NEG_INF = float("-inf")


class NonFiniteComputationError(RuntimeError):
    """Raised when a score/loss/gradient leaves the finite float64 range.

    The caller (``TrainingState``) converts this into an HTTP 422 whole-step
    rejection *before* any weight mutation, so the towers keep their previous
    values and the next valid batch trains exactly as if this request had
    never been sent.
    """

    def __init__(self, stage: str, reason: str):
        super().__init__(f"{stage}: {reason}")
        self.stage = stage
        self.reason = reason


# --------------------------------------------------------------------------- #
# Tiling
# --------------------------------------------------------------------------- #
def iter_tiles(m: int, n: int, cap: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield half-open tiles ``(r0, r1, c0, c1)`` covering an ``M x N`` matrix.

    Every tile satisfies ``(r1 - r0) * (c1 - c0) <= cap`` and the tiles form a
    disjoint partition of all ``M * N`` pairs.

    When ``cap >= N`` a tile spans all columns of a block of rows
    (``r_block * N <= cap``).  When ``cap < N`` even one row does not fit, so
    each row is split into width-``cap`` segments.
    """
    if not isinstance(cap, int) or cap < 1:
        raise ValueError("score_cap must be a positive integer (>= 1)")
    if m < 1 or n < 1:
        raise ValueError("batch dimensions must be positive")

    if cap >= n:
        row_block = max(1, cap // n)
        for r0 in range(0, m, row_block):
            r1 = min(m, r0 + row_block)
            yield r0, r1, 0, n
    else:
        for r0 in range(m):
            for c0 in range(0, n, cap):
                c1 = min(n, c0 + cap)
                yield r0, r0 + 1, c0, c1


def tile_count(m: int, n: int, cap: int) -> int:
    return sum(1 for _ in iter_tiles(m, n, cap))


# --------------------------------------------------------------------------- #
# Positive-index construction / validation
# --------------------------------------------------------------------------- #
def build_positive_index_lists(
    image_ids: Sequence[str], text_ids: Sequence[str]
) -> tuple[list[list[int]], list[list[int]], list[dict]]:
    """Build the cartesian same-artifact positive index sets.

    Returns ``(pos_text_for_image, pos_image_for_text, missing)`` where
    ``missing`` lists every sample that has no positive counterpart.  The
    caller must reject the whole step when ``missing`` is non-empty.
    """
    text_by_id: dict[str, list[int]] = {}
    for j, tid in enumerate(text_ids):
        text_by_id.setdefault(str(tid), []).append(j)

    image_by_id: dict[str, list[int]] = {}
    for i, iid in enumerate(image_ids):
        image_by_id.setdefault(str(iid), []).append(i)

    pos_text_for_image = [text_by_id.get(str(iid), []) for iid in image_ids]
    pos_image_for_text = [image_by_id.get(str(tid), []) for tid in text_ids]

    missing: list[dict] = []
    for i, iid in enumerate(image_ids):
        if not pos_text_for_image[i]:
            missing.append(
                {"side": "image", "index": i, "artifact_id": str(iid),
                 "reason": "no text with the same artifact number"}
            )
    for j, tid in enumerate(text_ids):
        if not pos_image_for_text[j]:
            missing.append(
                {"side": "text", "index": j, "artifact_id": str(tid),
                 "reason": "no image with the same artifact number"}
            )
    return pos_text_for_image, pos_image_for_text, missing


# --------------------------------------------------------------------------- #
# Tile masks
# --------------------------------------------------------------------------- #
def _row_positive_mask(
    r0: int, r1: int, c0: int, c1: int, pos_cols_by_row: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Bool mask of shape ``(r1-r0, c1-c0)`` for row-side positives in a tile."""
    r, c = r1 - r0, c1 - c0
    mask = torch.zeros((r, c), dtype=torch.bool)
    for lr, gi in enumerate(range(r0, r1)):
        for gj in pos_cols_by_row[gi]:
            if c0 <= gj < c1:
                mask[lr, gj - c0] = True
    return mask


def _col_positive_mask(
    r0: int, r1: int, c0: int, c1: int, pos_rows_by_col: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Bool mask of shape ``(r1-r0, c1-c0)`` for column-side positives in a tile."""
    r, c = r1 - r0, c1 - c0
    mask = torch.zeros((r, c), dtype=torch.bool)
    for lc, gj in enumerate(range(c0, c1)):
        for gi in pos_rows_by_col[gj]:
            if r0 <= gi < r1:
                mask[gi - r0, lc] = True
    return mask


def _merge_running_max(
    max_acc: torch.Tensor,
    sum_acc: torch.Tensor,
    idx: torch.Tensor,
    tile_max: torch.Tensor,
    tile_sum: torch.Tensor,
) -> None:
    """Fold a tile's per-line max-shift stats into running accumulators.

    ``tile_sum[k]`` is ``sum exp(x_tile - tile_max[k])`` *inside this tile*
    (so the maximising entry contributes exactly 1).  Afterwards ``sum_acc``
    holds ``sum exp(x_global - max_acc)`` over every tile seen for the line.
    The first tile touching a line starts from the mathematical identity
    ``exp(-inf) = 0`` (handled explicitly, since ``exp(-inf - finite)`` would
    emit NaN gradients on some autograd paths).
    """
    old_max = max_acc[idx]
    new_max = torch.maximum(old_max, tile_max)
    first_tile = torch.isneginf(old_max)
    shifted_old = torch.where(
        first_tile,
        torch.zeros_like(old_max),
        torch.exp(old_max - new_max),
    )
    sum_acc[idx] = (
        sum_acc[idx] * shifted_old + tile_sum * torch.exp(tile_max - new_max)
    )
    max_acc[idx] = new_max


def _merge_positive_sums(
    max_acc: torch.Tensor,
    sum_acc: torch.Tensor,
    idx: torch.Tensor,
    tile_max: torch.Tensor,
    tile_sum: torch.Tensor,
) -> None:
    """Fold positive-only per-line tile stats into the running accumulators.

    Lines whose tile contains no positive entry have ``tile_max = -inf`` /
    ``tile_sum = 0`` and are simply skipped (their accumulators stay at the
    initial empty state).
    """
    active = torch.isfinite(tile_max)
    if not bool(active.any()):
        return
    sel = active.nonzero(as_tuple=False).flatten()
    ai = idx[sel]
    tm = tile_max[sel]
    ts = tile_sum[sel]

    old_max = max_acc[ai]
    new_max = torch.maximum(old_max, tm)
    first_tile = torch.isneginf(old_max)
    shifted_old = torch.where(
        first_tile,
        torch.zeros_like(old_max),
        torch.exp(old_max - new_max),
    )
    sum_acc[ai] = sum_acc[ai] * shifted_old + ts * torch.exp(tm - new_max)
    max_acc[ai] = new_max


# --------------------------------------------------------------------------- #
# Chunked stable statistics (used by the custom Function forward)
# --------------------------------------------------------------------------- #
def chunked_statistics(
    P: torch.Tensor,
    Q: torch.Tensor,
    pos_cols_by_row: Sequence[Sequence[int]],
    pos_rows_by_col: Sequence[Sequence[int]],
    cap: int,
) -> dict:
    """Bounded tile pass returning the max-shift softmax statistics.

    The returned dict holds, per row/column, the running maximum and the
    shifted exponential total ``sum exp(s - max)`` for both the full candidate
    set and the positive-only set.  Log-sum-exps are reconstructed as
    ``max + log(sum)`` only when needed; all stored exponents are <= 0, so no
    intermediate value can overflow.
    """
    m = P.shape[0]
    n = Q.shape[0]
    dt = P.dtype
    device = P.device

    row_max = torch.full((m,), NEG_INF, dtype=dt, device=device)
    row_sum = torch.zeros((m,), dtype=dt, device=device)
    col_max = torch.full((n,), NEG_INF, dtype=dt, device=device)
    col_sum = torch.zeros((n,), dtype=dt, device=device)
    rp_max = torch.full((m,), NEG_INF, dtype=dt, device=device)
    rp_sum = torch.zeros((m,), dtype=dt, device=device)
    cp_max = torch.full((n,), NEG_INF, dtype=dt, device=device)
    cp_sum = torch.zeros((n,), dtype=dt, device=device)

    n_tiles = 0
    for r0, r1, c0, c1 in iter_tiles(m, n, cap):
        n_tiles += 1
        # The only pairwise-score tensor materialised for this block:
        # r*c <= cap elements.
        T = P[r0:r1] @ Q[c0:c1].t()
        rr = torch.arange(r0, r1, device=device)
        cc = torch.arange(c0, c1, device=device)

        # ---- full-candidate row stats (image -> text) ----
        t_row_max = T.max(dim=1).values
        t_row_sum = torch.exp(T - t_row_max.unsqueeze(1)).sum(dim=1)
        _merge_running_max(row_max, row_sum, rr, t_row_max, t_row_sum)

        # ---- full-candidate column stats (text -> image) ----
        t_col_max = T.max(dim=0).values
        t_col_sum = torch.exp(T - t_col_max.unsqueeze(0)).sum(dim=0)
        _merge_running_max(col_max, col_sum, cc, t_col_max, t_col_sum)

        # ---- positive-only row stats; mask applied BEFORE exp ----
        mask_row = _row_positive_mask(r0, r1, c0, c1, pos_cols_by_row)
        masked_row = torch.where(mask_row, T, torch.full_like(T, NEG_INF))
        pr_max = masked_row.max(dim=1).values  # -inf on rows without a positive here
        pr_safe = torch.where(torch.isfinite(pr_max), pr_max, torch.zeros_like(pr_max))
        # Exponentiate only positive entries (via where, not via inf*0), so an
        # all-negative tile contributes exactly 0 instead of NaN.
        pr_exp = torch.where(
            mask_row, torch.exp(T - pr_safe.unsqueeze(1)), torch.zeros_like(T)
        )
        pr_sum = pr_exp.sum(dim=1)
        _merge_positive_sums(rp_max, rp_sum, rr, pr_max, pr_sum)

        # ---- positive-only column stats ----
        mask_col = _col_positive_mask(r0, r1, c0, c1, pos_rows_by_col)
        masked_col = torch.where(mask_col, T, torch.full_like(T, NEG_INF))
        pc_max = masked_col.max(dim=0).values
        pc_safe = torch.where(torch.isfinite(pc_max), pc_max, torch.zeros_like(pc_max))
        pc_exp = torch.where(
            mask_col, torch.exp(T - pc_safe.unsqueeze(0)), torch.zeros_like(T)
        )
        pc_sum = pc_exp.sum(dim=0)
        _merge_positive_sums(cp_max, cp_sum, cc, pc_max, pc_sum)
    return {
        "row_max": row_max,
        "row_sum": row_sum,
        "col_max": col_max,
        "col_sum": col_sum,
        "rp_max": rp_max,
        "rp_sum": rp_sum,
        "cp_max": cp_max,
        "cp_sum": cp_sum,
        "tile_count": n_tiles,
    }


def stable_loss_lines(
    full_max: torch.Tensor,
    full_sum: torch.Tensor,
    pos_max: torch.Tensor,
    pos_sum: torch.Tensor,
) -> torch.Tensor:
    """Per-line NLL of the positive probability sum, without LSE cancellation.

    The textbook form ``lse(full) - lse(positives)`` subtracts two numbers
    whose magnitude is the score magnitude: at tied scores of ``2**55`` the
    ``log(#candidates)`` gap is below float64 rounding and the loss silently
    becomes 0.  The algebraically identical but numerically safe form is::

        log(full_sum) - log(pos_sum) + (full_max - pos_max)

    The dominant ``full_max - pos_max`` term is kept as a *difference of the
    two maxima* (exact up to float64 rounding), never as
    ``exp(pos_max - full_max)`` -- the latter underflows to 0 on an 800-point
    gap and would turn the loss into +inf.  Equivalently, the only division
    happens between count-scale shifted sums (O(1)..O(batch size)), so the
    result stays accurate both at tied ``2**55`` scores and under extreme
    positive/negative separation.
    """
    return (
        torch.log(full_sum)
        - torch.log(pos_sum)
        + (full_max - pos_max)
    )


class ChunkedBidirLoss(torch.autograd.Function):
    """Custom autograd op implementing the chunked, overflow-proof loss.

    Forward computes the scalar loss (plus the two side means as auxiliary
    outputs) with the bounded tile pass.  Backward replays tiles, forms the
    exact analytic score gradient tile-by-tile with max-shift exponentials and
    accumulates ``grad_P`` / ``grad_Q`` through small chunk matmuls.
    """

    @staticmethod
    def forward(
        ctx,
        P: torch.Tensor,
        Q: torch.Tensor,
        pos_cols_by_row: Sequence[Sequence[int]],
        pos_rows_by_col: Sequence[Sequence[int]],
        m: int,
        n: int,
        cap: int,
    ):
        ctx.pos_cols_by_row = pos_cols_by_row
        ctx.pos_rows_by_col = pos_rows_by_col
        ctx.m = m
        ctx.n = n
        ctx.cap = cap

        with torch.no_grad():
            stats = chunked_statistics(
                P, Q, pos_cols_by_row, pos_rows_by_col, cap
            )
            n_tiles = stats["tile_count"]

            # Loss via the cancellation-safe formulation (see stable_loss_lines):
            # never subtract two score-magnitude log-sum-exps.
            loss_i2t = stable_loss_lines(
                stats["row_max"], stats["row_sum"],
                stats["rp_max"], stats["rp_sum"],
            ).mean()
            loss_t2i = stable_loss_lines(
                stats["col_max"], stats["col_sum"],
                stats["cp_max"], stats["cp_sum"],
            ).mean()
            loss = 0.5 * (loss_i2t + loss_t2i)

            if not (
                torch.isfinite(loss).item()
                and torch.isfinite(loss_i2t).item()
                and torch.isfinite(loss_t2i).item()
            ):
                raise NonFiniteComputationError(
                    "forward",
                    "non-finite loss produced (a pairwise score is outside the "
                    "finite float64 range); rejecting the step without touching "
                    "the weights",
                )

        ctx.n_tiles = n_tiles
        # Save the max-shift accumulators (O(M+N) scalars), never a score matrix.
        ctx.save_for_backward(
            P, Q,
            stats["row_max"], stats["row_sum"],
            stats["col_max"], stats["col_sum"],
            stats["rp_max"], stats["rp_sum"],
            stats["cp_max"], stats["cp_sum"],
        )
        # Total first (this is what the caller differentiates); the two side
        # means are auxiliary values for reporting only.
        return loss.detach(), loss_i2t.detach(), loss_t2i.detach()

    @staticmethod
    def backward(ctx, grad_loss, grad_i2t=None, grad_t2i=None):
        (
            P, Q,
            row_max, row_sum,
            col_max, col_sum,
            rp_max, rp_sum,
            cp_max, cp_sum,
        ) = ctx.saved_tensors
        m, n, cap = ctx.m, ctx.n, ctx.cap
        pos_cols_by_row = ctx.pos_cols_by_row
        pos_rows_by_col = ctx.pos_rows_by_col

        if grad_loss is None:
            grad_loss = torch.ones((), dtype=P.dtype, device=P.device)

        grad_P = torch.zeros_like(P)
        grad_Q = torch.zeros_like(Q)
        inv_m = 1.0 / m
        inv_n = 1.0 / n
        half = 0.5

        with torch.no_grad():
            for r0, r1, c0, c1 in iter_tiles(m, n, cap):
                # Recompute this tile's scores instead of retaining the full
                # matrix: at most cap pairwise scores are live here.
                T = P[r0:r1] @ Q[c0:c1].t()
                rr = torch.arange(r0, r1, device=P.device)
                cc = torch.arange(c0, c1, device=Q.device)

                # Full-candidate softmax probabilities via the *line* maximum.
                # Every exponent is <= 0, so this cannot overflow even when a
                # tile lacks the maximising entry (it just underflows to 0).
                p_row = torch.exp(T - row_max[rr].unsqueeze(1)) / row_sum[rr].unsqueeze(1)
                p_col = torch.exp(T - col_max[cc].unsqueeze(0)) / col_sum[cc].unsqueeze(0)

                # Positive softmax distributions, again max-shifted and with
                # the mask applied inside the exponential (via where, never
                # inf * 0), so all-negative tiles stay exactly zero.
                mask_row = _row_positive_mask(r0, r1, c0, c1, pos_cols_by_row)
                q_row = torch.where(
                    mask_row,
                    torch.exp(T - rp_max[rr].unsqueeze(1)) / rp_sum[rr].unsqueeze(1),
                    torch.zeros_like(T),
                )
                mask_col = _col_positive_mask(r0, r1, c0, c1, pos_rows_by_col)
                q_col = torch.where(
                    mask_col,
                    torch.exp(T - cp_max[cc].unsqueeze(0)) / cp_sum[cc].unsqueeze(0),
                    torch.zeros_like(T),
                )

                # dL/dS for this tile (see module docstring).
                G_t = grad_loss * half * (
                    inv_m * (p_row - q_row) + inv_n * (p_col - q_col)
                )

                # Accumulate projection-feature gradients chunk by chunk.
                grad_P[r0:r1] += G_t @ Q[c0:c1]
                grad_Q[c0:c1] += G_t.t() @ P[r0:r1]

            if not (torch.isfinite(grad_P).all() and torch.isfinite(grad_Q).all()):
                raise NonFiniteComputationError(
                    "backward",
                    "non-finite tower-input gradient produced; rejecting the "
                    "step without touching the weights",
                )

        return (
            grad_P,
            grad_Q,
            None,  # pos_cols_by_row
            None,  # pos_rows_by_col
            None,  # m
            None,  # n
            None,  # cap
        )
