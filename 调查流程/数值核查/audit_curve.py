"""相同横坐标、相同权重的全点和单点留出曲线复算。"""

from __future__ import annotations

import numpy as np

from audit_match import compare


def _fit(x, y, grid, method):
    if method == "linear":
        params, _, rank, _ = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)
        if rank != 2:
            raise ValueError("回归设计秩不足")
        return params, params[0] * grid + params[1]
    from scipy.optimize import least_squares
    from scipy.special import expit

    if x.min() < 0 or grid.min() < 0:
        raise ValueError("四参数曲线要求非负的原浓度")
    xx = np.where(x > 0, np.log(np.maximum(x, 1e-300)), -np.inf)
    gg = np.where(grid > 0, np.log(np.maximum(grid, 1e-300)), -np.inf)
    logx = xx[np.isfinite(xx)]
    if len(np.unique(logx)) < 4 or np.ptp(y) == 0:
        raise ValueError("四参数曲线需不同正浓度和变化的纵值")

    def predict(p, z):
        return p[0] + (p[1] - p[0]) * expit(p[3] * (z - p[2]))

    low = [-np.inf, -np.inf, logx.min() - 5, 0.05]
    high = [np.inf, np.inf, logx.max() + 5, 20]
    result = None
    for v in (0.25, 0.5, 0.75):
        initial = [y[x.argmin()], y[x.argmax()], np.quantile(logx, v), 1.0]
        fit = least_squares(
            lambda p: predict(p, xx) - y,
            initial,
            bounds=(low, high),
            max_nfev=1200,
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
        )
        if fit.success and np.linalg.matrix_rank(fit.jac) == 4 and (result is None or fit.cost < result.cost):
            result = fit
    if result is None or np.any(result.active_mask):
        raise ValueError("局部优化未收敛、秩不足或参数触界")
    return result.x, predict(result.x, gg)


def curve(x, y, grid, observed, error, method, coords, omit=True):
    k = len(x)
    if method not in ("linear", "four_pl") or type(omit) is not bool:
        raise ValueError("曲线参数有误")
    lo, hi = (5, 500) if method == "linear" else (8, 64)
    if not lo <= k <= hi or len(y) != k or len(np.unique(x)) != k:
        raise ValueError(f"该模型需要 {lo} 到 {hi} 个不重复自变量水平，须先明确如何汇总")
    if grid is None or len(grid) != len(observed) or len(np.unique(grid)) < lo - 1:
        raise ValueError("需给出足量的发表曲线横坐标")
    if not all(np.isfinite(z).all() for z in (x, y, grid, observed)):
        raise ValueError("曲线比较不跳过缺值")
    fits = []
    curves = {}
    for i in range(-1, k if omit else 0):
        use = np.arange(k) != i
        tag = coords[i] if i >= 0 else "all"
        try:
            params, pred = _fit(x[use], y[use], grid, method)
        except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
            fits.append(dict(omitted=tag, error=str(exc)))
            continue
        fits.append(dict(omitted=tag, parameters=params, **compare(pred, observed, error)))
        curves[tag] = pred
    if "all" not in curves:
        raise ValueError("全点模型失败，无法与删点模型比较")
    successes = [f["omitted"] for f in fits if f.get("all")]
    best = min((f for f in fits if "error" not in f), key=lambda f: (-f["hits"], f["cost"]))
    return (
        curves["all"],
        curves[best["omitted"]],
        dict(
            model=method,
            independent=x,
            inputs=y,
            grid=grid,
            coordinates=coords,
            variants=fits,
            successful=successes,
            best=best,
            failed=len(fits) - len(curves),
            formula="a*x+b" if method == "linear" else "L+(U-L)*expit(h*(log(x)-log(EC50)))，零浓度取 L",
            note="未加权最小二乘。四参数按 3 个起点局部拟合。只在登记过的模型和误差窗内比较，不反推实际删点行为。",
        ),
    )
