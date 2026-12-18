"""Practice MT and reciprocal TPe models with a transient at each scheduled break."""
import numpy as np
from scipy.optimize import least_squares
from analysis import analyze

SHAPES = ('exp', 'power', 'linear', 'step')
MODELS = [('exp', 'none', ''), ('power', 'none', '')]
MODELS += [(base, mode, shape) for shape in SHAPES for mode in ('add', 'mul')
           for base in ('exp', 'power')]
MODELS += [('exp', 'remaining', 'exp'), ('exp', 'shared', 'exp')]


def recovery(k, shape, f):
    if shape == 'exp':
        return np.exp(-f * k)
    if shape == 'power':
        return np.exp(-f * np.log1p(k))
    if shape == 'linear':
        return np.maximum(0, 1 - f * k)
    return (k < f).astype(float)


def predict(n, model, p):
    base, mode, shape = model
    a, b, c = p[:3]
    tail = b * np.exp(-c * (n if base == 'exp' else np.log1p(n)))
    level = a + tail
    if mode == 'none':
        return level
    f = c if mode == 'shared' else p[4]
    effect = (n > 100) * p[3] * recovery((n - 1) % 100, shape, f)
    scale = level if mode == 'mul' else tail if mode == 'remaining' else 1
    return level + scale * effect


def optimize(fun, seeds, low, high):
    best = None
    for seed in seeds:
        try:
            fit = least_squares(fun, np.clip(seed, low, high), bounds=(low, high),
                                x_scale='jac', max_nfev=1500)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if fit.success and np.isfinite(fit.cost) and (best is None or fit.cost < best.cost):
            best = fit
    return best


def step_params(k, residual, scale):
    numerator = np.maximum(0, np.cumsum(np.bincount(k, residual * scale, minlength=100)))
    denom = np.cumsum(np.bincount(k, scale ** 2, minlength=100))
    d = np.divide(numerator, denom, out=np.zeros(100), where=denom > 0)
    i = int(np.argmax(d * numerator))
    return [d[i], i + 1]


def bounds(shape):
    return (.001 if shape == 'power' else 1e-6, 1 if shape == 'linear' else 5)


def fit_recovery(k, means, weights, shape):
    if shape == 'step':
        return step_params(k, means * weights, weights)
    low, high = bounds(shape)
    seeds = [[max(1., means[0]), f] for f in (.02, .15, .8)]
    fit = optimize(lambda p: weights * (p[0] * recovery(k, shape, p[1]) - means),
                   seeds, [0, low], [np.inf, high])
    return None if fit is None else fit.x.tolist()


def fit_models(n, y, models, unit_scale=1):
    fitted, diagnostics = {}, []
    if len(n) < 8:
        return fitted, diagnostics
    y = y * unit_scale
    post = n > 100
    offsets = (n[post] - 1) % 100
    k, counts = np.unique(offsets, return_counts=True)
    for baseline in MODELS[:2]:
        base = baseline[0]
        lo, hi = bounds(base)
        low, high = [0, 0, lo], [np.inf, np.inf, hi]
        rates = (.002, .03, .3) if base == 'exp' else (.1, .5, 1.2)
        seeds = [[np.min(y), max(1., np.ptp(y)), c] for c in rates]
        fit = optimize(lambda p: predict(n, baseline, p) - y, seeds, low, high)
        if fit is None:
            continue
        fitted[baseline] = (fit.x, fit)
        if len(k) < 2 or not np.any(~post):
            continue
        level = predict(n, baseline, fit.x)
        means = np.bincount(offsets, (y - level)[post])[k] / counts
        curves = {}
        for shape in SHAPES:
            params = fit_recovery(k, means, np.sqrt(counts), shape)
            if params is not None:
                est = params[0] * recovery(k, shape, params[1])
                curves[shape] = dict(d=float(params[0]), f=float(params[1]),
                                     rmse=float(np.sqrt(np.average((est - means)**2, weights=counts))))
        diagnostics.append(dict(base=base, k=k.tolist(), count=counts.tolist(),
                                residual=means.tolist(), curves=curves))
        for model in models[2:]:
            kind, mode, shape = model
            if kind != base:
                continue
            if shape == 'step':
                def profile(p):
                    trend = predict(n[post], baseline, p)
                    scale = trend if mode == 'mul' else np.ones_like(trend)
                    return np.r_[p, step_params(offsets, y[post] - trend, scale)]
                joint = optimize(lambda p: predict(n, model, profile(p)) - y,
                                 [fit.x, seeds[0], seeds[-1]], low, high)
                if joint is not None:
                    fitted[model] = (profile(joint.x), joint)
                continue
            curve = curves.get(shape, dict(d=1., f=.1))
            scale = level[post] if mode == 'mul' else level[post] - fit.x[0] if mode == 'remaining' else [1.]
            d = max(curve['d'], 1.) / max(1., scale[0])
            start = [[*fit.x, d, f] for f in (curve['f'], .02, .5)]
            lower, upper = [*low, 0], [*high, np.inf]
            if mode == 'shared':
                start = [[*fit.x, d], [*seeds[0], d], [*seeds[1], d]]
            else:
                lower.append(bounds(shape)[0])
                upper.append(bounds(shape)[1])
            joint = optimize(lambda p: predict(n, model, p) - y, start, lower, upper)
            if joint is not None:
                fitted[model] = (joint.x, joint)
    if unit_scale != 1:
        for model, (params, fit) in fitted.items():
            p = params.copy()
            p[:2] /= unit_scale
            if model[1] in ('add', 'shared'):
                p[3] /= unit_scale
            fitted[model] = (p, fit)
        for diag in diagnostics:
            diag['residual'] = [v / unit_scale for v in diag['residual']]
            for curve in diag['curves'].values():
                curve['d'] /= unit_scale
                curve['rmse'] /= unit_scale
    return fitted, diagnostics


def compare(observed, unit_scale=1):
    n = np.array(observed['observedX'], dtype=int)
    y = np.array(observed['observedY'], dtype=float)
    full, diagnostics = fit_models(n, y, MODELS, unit_scale)
    folds = []
    for start in (101, 201, 301):
        test = (n >= start) & (n < start + 100)
        train, _ = fit_models(n[~test], y[~test], MODELS, unit_scale) if test.any() else ({}, [])
        folds.append((test, train))
    results = {}
    grid = np.arange(1, 401)
    for i, model in enumerate(MODELS, 1):
        item = dict(**observed, ok=model in full, model=f'M{i}', points=len(n))
        results[item['model']] = item
        if model not in full:
            item['warning'] = '有効試行が8点未満' if len(n) < 8 else '休憩前後のデータ不足または推定失敗'
            continue
        p, fit = full[model]
        errors = []
        scores = []
        for test, train in folds:
            if model in train:
                err = predict(n[test], model, train[model][0]) - y[test]
                errors.append(err)
                scores.append(float(np.sqrt(np.mean(err**2))))
            else:
                scores.append(None)
        cv = float(np.sqrt(np.mean(np.concatenate(errors)**2))) if len(errors) == 3 else None
        sse = float(np.sum((predict(n, model, p) - y)**2))
        total = float(np.sum((y - y.mean())**2))
        r2 = 1 - sse / total if total else None
        size, params = len(n), len(p) + 1
        adj = 1 - (1 - r2) * (size - 1) / (size - len(p)) if total else None
        aicc = (size * np.log(sse / size) + 2 * params * size / (size - params - 1)
                if sse > 0 and size > params + 1 else None)
        warnings = []
        if np.any(fit.active_mask) or (model[2] == 'step' and (p[3] == 0 or p[4] in (1, 100))):
            warnings.append('制約境界')
        if np.linalg.cond(fit.jac) > 1e8:
            warnings.append('係数推定が不安定')
        if cv is None:
            warnings.append('3分割CV不可')
        item.update(x=grid.tolist(), y=predict(grid, model, p).tolist(), params=p.tolist(),
                    r2=r2, adjusted=adj, rmse=(sse / size)**.5, aicc=aicc, cv=cv,
                    folds=scores, warning='・'.join(warnings))
    return results, diagnostics


def analyze_breaks(rows, options):
    if (options['phase'] != 'practice' or options['trialStart'] != 1 or options['trialEnd'] != 400
            or options['mtOutlier'] != 'none' or options['excludeBoundaryTrials']):
        raise ValueError('practice 1〜400試行・MT外れ値除外なし・境界除外なしで指定してください')
    metric = options.get('regressionMetric', 'MT')
    if metric not in ('MT', '1/TPe'):
        raise ValueError('回帰対象はMTまたは1/TPeを指定してください')
    inverse = metric == '1/TPe'
    observations = []
    result = analyze(rows, options, include_fits=False, observations=observations,
                     observation_metric='TPe' if inverse else 'MT', include_c2_c3=True)
    result.update(regressionFits={}, diagnostics=[])
    for observed in observations:
        fits, diagnostics = compare(observed, unit_scale=1000 if inverse else 1)
        result['diagnostics'].append(dict(condition=observed['condition'], participant=observed['participant'],
                                          baselines=diagnostics))
        for key, fit in fits.items():
            result['regressionFits'].setdefault(key, []).append(fit)
    return result
