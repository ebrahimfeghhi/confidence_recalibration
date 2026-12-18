"""CPU metric shared by the proposed experiment and the static audit."""
import numpy as np


def fitted_rmsd(mobile, reference):
    """Equal-weight optimal proper-rotation RMSD; inputs and output in Å."""
    mobile, reference = np.asarray(mobile, dtype=float), np.asarray(reference, dtype=float)
    if (mobile.shape != reference.shape or mobile.ndim != 2 or mobile.shape[1] != 3
            or len(mobile) < 3 or not np.isfinite(mobile).all() or not np.isfinite(reference).all()):
        raise ValueError('RMSD requires corresponding finite (N, 3) arrays, N >= 3')
    x, y = mobile - mobile.mean(0), reference - reference.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    residual = x @ u @ correction @ vt - y
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def summarize_replicas(values):
    """Require equal, complete finite time grids; exclude initial frame upstream."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError('Each replica must have the complete finite post-start time grid')
    replicas = [{'mean': float(row.mean()), 'sd': float(row.std(ddof=0)),
                 'max': float(row.max())} for row in values]
    return {'replicas': replicas, **{f'replica_averaged_{key}': float(np.mean([r[key] for r in replicas]))
                                    for key in ('mean', 'sd', 'max')}}
