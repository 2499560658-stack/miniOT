"""Log-domain evaluation of the author's Sinkhorn updates; original backward is retained."""
import contextlib
import math
import time
import torch

RECORDER = None


def sinkhorn_inline_log(M, r=None, c=None, gamma=1.0, eps=1e-6, maxiters=1000, logspace=False):
    """Same initialization, scaling order and absolute stopping test as ddn._sinkhorn_inline.

    No clipping, regularization change, different marginals, or new gradient formula.
    ``logspace`` keeps its author meaning (input positive Q), distinct from log arithmetic.
    """
    started = time.perf_counter()
    B, H, W = M.shape
    assert r is None or r.shape in [(B, H), (1, H)]
    assert c is None or c.shape in [(B, W), (1, W)]
    assert maxiters > 0 and gamma > 0 and eps >= 0
    if logspace:
        assert torch.all(M > 0)
        log_p = gamma * torch.log(M)
    else:
        log_p = -gamma * (M - torch.amin(M, 2, keepdim=True))
    log_r = -math.log(H) if r is None else torch.log(r).unsqueeze(2)
    log_c = -math.log(W) if c is None else torch.log(c).unsqueeze(1)
    target_c = 1. / W if c is None else c
    # Preserve the author's exact beta-c broadcasting, including batched nonuniform inputs.
    stopping_c = 1. / W if c is None else c.unsqueeze(1)
    for i in range(maxiters):
        log_p -= torch.logsumexp(log_p, dim=2, keepdim=True)
        log_p += log_r
        log_beta = torch.logsumexp(log_p, dim=1)
        stopping_error = torch.max(torch.abs(torch.exp(log_beta) - stopping_c))
        if stopping_error <= eps:
            break
        log_p -= log_beta.unsqueeze(1)
        log_p += log_c
    p = torch.exp(log_p)
    if not torch.isfinite(p).all() or not (p.sum(1) > 0).all() or not (p.sum(2) > 0).all():
        raise FloatingPointError('Nonfinite/empty transport marginal after log-domain author updates')
    if RECORDER is not None:
        target_r = 1. / H if r is None else r
        row_error = (p.sum(2) - target_r).abs().max().item()
        col_error = (p.sum(1) - target_c).abs().max().item()
        RECORDER({'iterations_executed': i + 1, 'maxiters': maxiters, 'eps': eps,
                  'author_stopping_test_error': stopping_error.item(),
                  'author_stopping_test_satisfied': bool(stopping_error <= eps),
                  'returned_row_max_abs_error': row_error, 'returned_column_max_abs_error': col_error,
                  'returned_row_max_relative_error_uniform': row_error * H if r is None else None,
                  'returned_column_max_relative_error_uniform': col_error * W if c is None else None,
                  'total_mass': p.sum().item(), 'seconds': time.perf_counter() - started})
    return p


@contextlib.contextmanager
def use_log_forward(ddn, recorder=None):
    """Temporarily replace only the original module's forward normalization function."""
    global RECORDER
    old_function, old_recorder = ddn._sinkhorn_inline, RECORDER
    ddn._sinkhorn_inline, RECORDER = sinkhorn_inline_log, recorder
    try:
        yield
    finally:
        ddn._sinkhorn_inline, RECORDER = old_function, old_recorder
