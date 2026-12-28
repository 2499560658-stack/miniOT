"""Explicit scoped numerical-budget adapter; never edit installed source files."""
import inspect
import time
import numpy as np
from ot.bregman import sinkhorn_log


class InnerSolveNotConverged(RuntimeError):
    pass


class InnerSinkhornBudget:
    def __init__(self, gw_module, progress, max_iterations=10000, epsilon=.0005, stage='real_data'):
        self.module = gw_module
        self.progress = progress
        self.max_iterations = max_iterations
        self.epsilon = epsilon
        self.stage = stage
        self.records = []
        self.original = None
        self.bound = None

    def __enter__(self):
        self.original = self.module.sinkhorn
        signature = inspect.signature(self.original)
        assert signature.parameters['numItermax'].default == 1000
        assert signature.parameters['stopThr'].default == 1e-9
        assert signature.parameters['log'].default is False
        assert self.max_iterations >= 10000
        self.bound = self.solve
        # Affect only the sinkhorn alias imported by this GW module.
        self.module.sinkhorn = self.bound
        return self

    def __exit__(self, exc_type, exc, traceback):
        current = self.module.sinkhorn
        self.module.sinkhorn = self.original
        assert current is self.bound, 'GW solver alias changed unexpectedly'
        return False

    def solve(self, a, b, cost, reg, *args, **kwargs):
        assert not args and not kwargs, 'Expected the original four-argument GW inner call'
        assert float(reg) == self.epsilon, 'Do not change epsilon inside the adapter'
        if not np.isfinite(cost).all():
            self.progress({'event': 'inner_sinkhorn_nonfinite_cost', 'stage': self.stage,
                           'call': len(self.records) + 1, 'shape': list(cost.shape)})
            raise InnerSolveNotConverged('GW supplied a cost matrix with nonfinite values')

        started = time.perf_counter()
        self.progress({'event': 'inner_sinkhorn_started', 'call': len(self.records)+1,
                       'stage': self.stage, 'solver': 'sinkhorn_log', 'epsilon': float(reg),
                       'max_iterations': self.max_iterations})
        coupling, details = sinkhorn_log(a, b, cost, reg,
            numItermax=self.max_iterations, stopThr=1e-9, log=True, warn=True,
            verbose=self.stage != 'adapter_preflight')
        errors = [float(x) for x in details.get('err', [])]
        last = errors[-1] if errors else float('inf')
        finite = np.isfinite(coupling).all() and np.isfinite(last)
        row_error = float(abs(coupling.sum(axis=1)-a).max()) if finite else None
        col_error = float(abs(coupling.sum(axis=0)-b).max()) if finite else None
        converged = bool(finite and last < 1e-9 and row_error < 1e-6 and col_error < 1e-6)
        record = {'call': len(self.records)+1, 'stage': self.stage, 'solver': 'sinkhorn_log',
            'epsilon': float(reg), 'max_iterations': self.max_iterations,
            'iterations_executed': int(details['niter'])+1,
            'last_checked_residual': last if np.isfinite(last) else None,
            'stop_threshold_unchanged': 1e-9, 'source_marginal_max_abs_error': row_error,
            'target_marginal_max_abs_error': col_error,
            'converged': converged, 'seconds': time.perf_counter()-started,
            'error_history': [x if np.isfinite(x) else None for x in errors]}
        self.records.append(record)
        self.progress(dict({k: v for k, v in record.items() if k != 'error_history'},
                           event='inner_sinkhorn_completed',
                           residual_tail=record['error_history'][-10:]))
        if not converged:
            raise InnerSolveNotConverged(
                f'Inner Sinkhorn failed the residual/marginal checks with budget {self.max_iterations}; '
                f'residual={last:.6g}, source_error={row_error}, target_error={col_error}')
        return coupling


def runtime_probe(gw_module, progress):
    original = gw_module.sinkhorn
    a = np.array([.5, .5])
    cost = np.array([[1., 1.01], [1.01, 1.]])
    with InnerSinkhornBudget(gw_module, progress, stage='adapter_preflight') as adapter:
        coupling = gw_module.sinkhorn(a, a, cost, .0005)
    assert gw_module.sinkhorn is original
    diagonal = .5/(1+np.exp(-.01/.0005))
    expected = np.array([[diagonal, .5-diagonal], [.5-diagonal, diagonal]])
    np.testing.assert_allclose(coupling, expected, atol=1e-12, rtol=0)
    return {'analytic_2x2_coupling_passed': True, 'solver_alias_restored': True,
            'calls': adapter.records}
