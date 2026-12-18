import math
import unittest
from unittest.mock import patch

import numpy as np
import break_regression as br
from analysis import REGRESSION_MODELS, aggregate, analyze, analyze_regressions, clip_points, core_ip, curve, event_region, fit_curve, fit_regression_model, mt_outliers, regression_value, trajectory_metrics, trial_range


class AnalysisTests(unittest.TestCase):
    def test_variance_we_trends(self):
        rows = [dict(participant=p, condition='C2', phase='post', n=n, countedAsTrial=True,
                     coreExitMs=1000, source='test.csv', line=i+2, attempt=i+1,
                     errorType='none', region='none',
                     coreMtMs=dict(MT=mt, TPe=1, ER=0, We=we),
                     mtMs=dict(MT=mt*2 if mt is not None else None, TPe=1, ER=0, We=we*3 if we is not None else None))
                for i, (p, n, mt, we) in enumerate([
                    ('001', 1, 100, 2), ('001', 2, 300, 4),
                    ('002', 1, 1000, 10), ('002', 2, 1000, None), ('002', 3, 1000, 20),
                    ('003', 1, 5000, 0), ('001', 11, None, 8)])]
        options = dict(scope='coreMtMs', phase='post', mode='mean', bin=10,
                       participants=['001', '002', '003'], conditions=['C2'], exclude=True)
        result = analyze(rows, options)
        line = result['series'][0]
        self.assertEqual(line['MTVariance'], [10000, None])
        self.assertEqual(line['We'], [6, 8])
        self.assertEqual(line['MTVarianceParticipants'], [2, 0])
        self.assertEqual(line['WeParticipants'], [3, 1])
        self.assertEqual(result['missing']['We'], 1)
        options['scope'] = 'mtMs'
        line = analyze(rows, options)['series'][0]
        self.assertEqual(line['MTVariance'], [40000, None])
        self.assertEqual(line['We'], [18, 24])
        options.update(scope='coreMtMs', mode='individual', participants=['001'])
        self.assertEqual(analyze(rows, options)['series'][0]['MTVariance'], [20000, None])
        rows[1]['coreExitMs'] = None
        line = analyze(rows, options)['series'][0]
        self.assertEqual(line['MTVariance'], [None, None])
        self.assertEqual(line['We'], [2, 8])
        options.update(exclude=False, trialStart=2, trialEnd=3)
        self.assertEqual(analyze(rows, options)['series'][0]['We'], [4])
        options.update(trialStart=1, trialEnd=None, bin=50)
        self.assertAlmostEqual(analyze(rows, options)['series'][0]['We'][0], 14/3)

    def test_effective_width(self):
        from analysis import effective_width
        normal = np.array([.5, math.sqrt(3)/2])
        points = np.column_stack(([0, 1, 2], np.outer([-1, 0, 1], normal)))
        self.assertAlmostEqual(effective_width(points), 4.133)
        self.assertAlmostEqual(effective_width(points + [0, 100, 100]), 4.133)
        self.assertIsNone(effective_width(points[:1]))
        self.assertIsNone(effective_width(None))
        self.assertEqual(effective_width(np.zeros((2, 3))), 0)

    def test_core_exit_filter(self):
        rows = [dict(participant='001', n=i+1, success=False, countedAsTrial=counted,
                     coreExitMs=exit_time, phase='practice', condition='C2',
                     source='test.csv', line=i+2, attempt=i+1, errorType='deviation', region='inside',
                     IP=10, coreMtMs=dict(MT=100, ER=1, TPe=2), mtMs=dict(MT=200, ER=1, TPe=4))
                for i, (counted, exit_time) in enumerate([(True, 1000), (True, None),
                                                          (False, 1000), (False, None), (True, 0)])]
        options = dict(scope='coreMtMs', phase='practice', mode='mean', bin=10,
                       participants=['001'], conditions=['C2'], exclude=True)
        for scope in ('coreMtMs', 'mtMs'):
            options['scope'] = scope
            result = analyze(rows, options)
            self.assertEqual(result['included'], 2)
            self.assertEqual([r['reason'] for r in result['excluded']],
                             ['coreExitMs欠損', 'countedAsTrial=false', 'countedAsTrial=false / coreExitMs欠損'])
            self.assertEqual(result['summary'][0]['rows'], 2)
            self.assertEqual(result['regions']['inside'], 2)
            self.assertEqual(result['series'][0]['IP'], [10])
            for fit in (result['fits'][0], result['inverseFits'][0]):
                self.assertEqual(fit['observedX'], [1, 5])
        options['exclude'] = False
        self.assertEqual(analyze(rows, options)['included'], 5)
        options.update(exclude=True, trialStart=1, trialEnd=1)
        self.assertEqual(analyze(rows, options)['excluded'], [])

    def test_counted_failure_is_included(self):
        rows = [dict(coreExitMs=1000, participant='001', n=1, success=success, countedAsTrial=counted,
                     phase='post', condition='C2', source='test.csv', line=i+2, attempt=i+1,
                     errorType=error, region='none', coreMtMs=dict(MT=mt, ER=0, TPe=1))
                for i, (success, counted, error, mt) in enumerate([
                    (True, True, 'none', 100),
                    (False, True, 'near_goal_pointerup', 300),
                    (False, False, 'pointerup_mid_path', 800)])]
        options = dict(scope='coreMtMs', phase='post', mode='mean', bin=10,
                       participants=['001'], conditions=['C2'], exclude=True)
        result = analyze(rows, options)
        self.assertEqual(result['included'], 2)
        self.assertEqual(result['summary'][0]['MT'], 200)
        self.assertIn('pointerup_mid_path', result['excluded'][0]['reason'])
        options['exclude'] = False
        rows.extend([dict(rows[0], errorType='excessive_deviation'),
                     dict(rows[1], coreExitMs=None)])
        result = analyze(rows, options)
        self.assertEqual(result['included'], 3)
        self.assertEqual(result['erIncluded'], 3)
        self.assertEqual({r['category']: r['er'] for r in result['errorReport']},
                         dict(none=1, near_goal_with_exit=1, near_goal_missing=1,
                              excessive_deviation=0, pointerup_mid_path=0))

    def test_core_ip_units(self):
        self.assertAlmostEqual(core_ip(1000, 1350, 70), 1000 / (1350 / 70))
        for values in [(None, 10, 2), (100, 0, 2), (100, 10, -1), (100, 'nan', 2), (0, 10, 2)]:
            self.assertIsNone(core_ip(*values))

    def test_ip_trend_scope_and_filters(self):
        rows = []
        for p, n, countedAsTrial, ip in [('001', 1, True, 10), ('001', 2, True, 30),
                                   ('002', 1, True, 100), ('002', 2, False, 900),
                                   ('002', 3, True, None), ('002', 96, True, 800)]:
            rows.append(dict(coreExitMs=1000, participant=p, n=n, countedAsTrial=countedAsTrial, phase='post', condition='C1',
                             source='test.csv', line=n, attempt=n, errorType='none', region='none', IP=ip,
                             coreMtMs=dict(MT=100, ER=0, TPe=1), mtMs=dict(MT=200, ER=0, TPe=2)))
        options = dict(scope='mtMs', phase='post', mode='mean', bin=10, participants=['001', '002'],
                       conditions=['C1'], exclude=True, excludeBoundaryTrials=True, mtOutlier='none')
        result = analyze(rows, options)
        self.assertEqual(result['series'][0]['IP'], [60])
        self.assertEqual(result['missing']['IP'], 1)
        self.assertEqual(result['summary'][0]['IPParticipants'], 2)
        options['scope'] = 'coreMtMs'
        self.assertEqual(analyze(rows, options)['series'][0]['IP'], [60])
        options.update(trialStart=2, trialEnd=3)
        result = analyze(rows, options)
        self.assertEqual(result['series'][0]['IP'], [30])
        self.assertEqual(result['series'][0]['x'], [2.5])
        options.update(mode='individual', trialStart=1, trialEnd=None)
        self.assertEqual([line['IP'] for line in analyze(rows, options)['series']], [[20], [100]])

    def test_width_uses_perpendicular_axis(self):
        direction = np.array([math.sqrt(3) / 2, -.5])
        normal = np.array([.5, math.sqrt(3) / 2])
        coords = np.outer([0, 10, 20], direction) + np.outer([-1, 0, 1], normal)
        points = np.column_stack(([0, 500, 1000], coords))
        expected = 2 * math.sqrt(101) / 4.133
        self.assertAlmostEqual(trajectory_metrics(points, 1000), expected)
        shifted = points.copy()
        shifted[:, 1:] += 100
        self.assertAlmostEqual(trajectory_metrics(shifted, 1000), expected)

    def test_clip_interpolates_both_boundaries(self):
        points = np.array([[0, 0, 0], [10, 20, 10], [20, 40, 0]])
        np.testing.assert_allclose(clip_points(points, 5, 15), [[5, 10, 5], [10, 20, 10], [15, 30, 5]])
        self.assertIsNone(clip_points(points, None, 15))
        self.assertIsNone(clip_points(points, 0, 21))

    def test_event_overlap(self):
        self.assertEqual(event_region([dict(startMs=1, endMs=3)], 5, 10), 'outside')
        self.assertEqual(event_region([dict(startMs=4, endMs=7)], 5, 10), 'both')
        self.assertEqual(event_region([dict(startMs=6, endMs=7)], 5, 10), 'inside')
        self.assertEqual(event_region([dict(startMs=5, endMs=5)], 5, 10), 'inside')
        self.assertEqual(event_region([dict(startMs=1, endMs=3)], None, 10), 'unknown')

    def test_equal_participants_and_er_denominator(self):
        rows = []
        for p, n, countedAsTrial, mt, er in [('001', 1, True, 100, 1), ('001', 2, True, 300, 0),
                                     ('002', 1, True, 1000, 0), ('002', 2, False, 5000, 0)]:
            rows.append(dict(coreExitMs=1000, participant=p, n=n, countedAsTrial=countedAsTrial, phase='post', condition='C1',
                             source='test.csv', line=n, attempt=n, errorType='deviation' if er else 'none',
                             region='inside' if er else 'none', coreMtMs=dict(MT=mt, ER=er, TPe=1)))
        options = dict(scope='coreMtMs', phase='post', mode='mean', bin=10,
                       participants=['001', '002'], conditions=['C1'], exclude=True)
        result = analyze(rows, options)
        self.assertEqual(result['included'], 3)
        self.assertEqual(result['summary'][0]['MT'], 600)
        self.assertEqual(result['summary'][0]['ER'], 25)
        self.assertEqual(len(result['excluded']), 1)
        self.assertEqual(result['series'][0]['x'], [5.5])
        self.assertEqual(aggregate(rows[:2], 'ER', 'coreMtMs'), 50)

    def test_deviation_filter_preserves_er(self):
        rows = [dict(participant='001', condition='C2', phase='practice', n=n,
                     countedAsTrial=True, coreExitMs=100, source='test.csv', line=n, attempt=n,
                     errorType='deviation', region=region, IP=n,
                     coreMtMs=dict(MT=n*10, ER=core_er, TPe=n, We=n),
                     mtMs=dict(MT=n*20, ER=1, TPe=n, We=n))
                for n, region, core_er in [(1, 'inside', 1), (2, 'outside', 0)]]
        opts = dict(scope='coreMtMs', phase='practice', mode='mean', bin=10,
                    participants=['001'], conditions=['C2'], exclude=True, excludeDeviation=True)
        result = analyze(rows, opts)
        self.assertEqual(result['fits'][0]['observedX'], [2])
        self.assertEqual(result['summary'][0]['MT'], 20)
        self.assertEqual(result['series'][0]['ER'], [50])
        self.assertEqual(result['summary'][0]['erRows'], 2)
        self.assertEqual(result['series'][0]['We'], [2])
        kept = analyze(rows, dict(opts, excludeDeviation=False))
        self.assertEqual(kept['summary'][0]['MT'], 15)
        self.assertEqual(kept['summary'][0]['ER'], 50)
        full = analyze(rows, dict(opts, scope='mtMs'))
        self.assertEqual(full['included'], 0)
        self.assertIsNone(full['summary'][0]['MT'])
        self.assertEqual(full['summary'][0]['ER'], 100)
        self.assertEqual(full['series'][0]['ER'], [100])

    def test_deviation_modes_by_error_type(self):
        cases = [('none', 'none'), ('deviation', 'inside'), ('deviation', 'outside'),
                 ('near_goal_pointerup', 'none'), ('excessive_deviation', 'inside'),
                 ('pointerup_mid_path', 'none')]
        rows = [dict(participant='001', condition='C2', phase='practice', n=n, attempt=n,
                     source='test.csv', line=n, countedAsTrial=True, coreExitMs=100,
                     errorType=error, region=region,
                     coreMtMs=dict(MT=n, TPe=n, ER=int(error == 'near_goal_pointerup' or (error == 'deviation' and region == 'inside'))),
                     mtMs=dict(MT=n, TPe=n, ER=int(error in ('deviation', 'near_goal_pointerup'))))
                for n, (error, region) in enumerate(cases, 1)]
        for scope, err_count, all_kept in [('coreMtMs', 2, [1, 3]), ('mtMs', 3, [1])]:
            for enabled, mode, kept in [(True, 'all', all_kept), (True, 'except_deviation', [1, 2, 3, 4]),
                                        (False, 'all', [1, 2, 3, 4]), (False, 'except_deviation', [1, 2, 3, 4])]:
                with self.subTest(scope=scope, enabled=enabled, mode=mode):
                    options = dict(scope=scope, phase='practice', mode='mean', bin=10, exclude=True,
                                   participants=['001'], conditions=['C2'], excludeDeviation=enabled, deviationMode=mode)
                    result = analyze(rows, options)
                    for fit in (result['fits'][0], result['inverseFits'][0]):
                        self.assertEqual(fit['observedX'], kept)
                    self.assertEqual(result['included'], len(kept))
                    self.assertEqual(result['erIncluded'], 4)
                    self.assertEqual(result['errorCount'], err_count)
                    self.assertEqual(result['summary'][0]['ER'], 100 * err_count / 4)
                    report = {r['category']: r['other'] for r in result['errorReport']}
                    self.assertEqual(report['near_goal_with_exit'], int(4 in kept))
                    self.assertEqual(report['deviation'], sum(n in kept for n in (2, 3)))

    def test_missing_er_is_not_zero(self):
        self.assertIsNone(aggregate([{'coreMtMs': {'ER': None}}], 'ER', 'coreMtMs'))
        self.assertIsNone(trajectory_metrics(np.array([[0, 0, 0], [1, 0, 0]]), 1))

    def test_regression_recovers_curve(self):
        x = np.arange(1, 101, dtype=float)
        y = curve(x, [300, 1500, 4, .6])
        result = fit_curve(x, y)
        self.assertTrue(result['ok'])
        self.assertLess(result['rmse'], .01)
        self.assertGreater(result['r2'], .99999)
        self.assertFalse(fit_curve([1, 2], [5, 4])['ok'])

    def test_extended_regression_models(self):
        x = np.arange(1, 101, dtype=float)
        parameters = {
            'power_rate': [1500., -.3],
            'asymptotic_power': [300., 1200., .6],
            'exponential': [300., 1200., .02],
            'lower_limit': [300., 1200., .6],
            'unlearnable': [1500., .2, .6],
            'experience': [3000., 10., .6],
            'changing_rate': [1500., -.5, 100.],
        }
        for model, params in parameters.items():
            with self.subTest(model=model):
                result = fit_regression_model(x, regression_value(model, x, params), model)
                self.assertTrue(result['ok'], result.get('message'))
                self.assertLess(result['rmse'], .01)
                self.assertEqual(tuple(result['parameters']), REGRESSION_MODELS[model]['parameters'])
        rate = fit_regression_model(x, regression_value('power_rate', x, parameters['power_rate']), 'power_rate')
        self.assertAlmostEqual(rate['parameters']['r'], 2 ** rate['parameters']['b'])
        lower = fit_regression_model(x, regression_value('lower_limit', x, parameters['lower_limit']), 'lower_limit')
        self.assertGreaterEqual(lower['parameters']['a'], lower['parameters']['c'])
        self.assertFalse(fit_regression_model(x[:7], x[:7], 'power_rate')['ok'])
        with self.assertRaises(ValueError):
            fit_regression_model(x, x, 'unknown')

    def test_regression_analysis_uses_filtered_mt(self):
        rows = [dict(coreExitMs=1000, participant='001', n=n, countedAsTrial=n != 2,
                     phase='practice', condition='C1', source='test.csv', line=n+1, attempt=n,
                     errorType='none', region='none', coreMtMs=dict(MT=1000 * n ** -.2, ER=0, TPe=2))
                for n in range(1, 21)]
        options = dict(scope='coreMtMs', phase='practice', mode='mean', bin=10,
                       participants=['001'], conditions=['C1'], exclude=True, mtOutlier='none')
        result = analyze_regressions(rows, options)
        self.assertEqual(list(result['regressionFits']), list(REGRESSION_MODELS))
        for fits in result['regressionFits'].values():
            self.assertEqual(fits[0]['observedX'], [1] + list(range(3, 21)))
        self.assertEqual(analyze(rows, options, include_fits=False)['fits'], [])

    def test_inverse_tpe_models(self):
        n = np.arange(1, 61)
        for model, rate in [('inverse_TPe_power', .45), ('inverse_TPe_exponential', .045)]:
            for first, limit in [(.020, .080), (.080, .020)]:
                weight = n**(-rate) if model == 'inverse_TPe_power' else np.exp(-rate*(n-1))
                y = limit + (first - limit)*weight
                fit = fit_regression_model(n, y, model)
                self.assertTrue(fit['ok'])
                np.testing.assert_allclose(list(fit['parameters'].values()), [first, limit, rate], rtol=1e-4)
                self.assertLess(fit['rmse'], .001)

    def test_tpe_regression_observations(self):
        samples = [('001', 1, 1), ('001', 1, 3), ('002', 1, 10),
                   ('001', 2, None), ('002', 2, 15), ('002', 3, None)]
        rows = [dict(coreExitMs=1000, participant=p, n=n, countedAsTrial=True,
                     phase='practice', condition='C1', source='test', line=i+2, attempt=i+1,
                     errorType='none', region='none', coreMtMs=dict(MT=300, ER=0, TPe=value))
                for i, (p, n, value) in enumerate(samples)]
        options = dict(scope='coreMtMs', phase='practice', mode='mean', bin=10,
                       participants=['001', '002'], conditions=['C1'], exclude=True, regressionMetric='1/TPe')
        result = analyze_regressions(rows, options)
        self.assertEqual(set(result['regressionFits']), {'inverse_TPe_power', 'inverse_TPe_exponential'})
        for models in result['regressionFits'].values():
            fit, = models
            self.assertEqual(fit['observedX'], [1, 2])
            np.testing.assert_allclose(fit['observedY'], [((1 + 1/3)/2 + 1/10)/2, 1/15])
            self.assertFalse(fit['ok'])
            self.assertEqual(fit['points'], 2)
        options.update(phase='post')
        self.assertFalse(any(analyze_regressions(rows, options)['regressionFits'].values()))

    def test_power_curve_units(self):
        x = np.arange(1, 41, dtype=float)
        for unit in (1, 1000):
            expected = [300 / unit, 1500 / unit, .6]
            y = curve(x, expected)
            result = fit_curve(x, y, unit_scale=unit, model='power')
            self.assertTrue(result['ok'])
            self.assertEqual(result['parameters']['E'], 0)
            np.testing.assert_allclose([result['parameters'][k] for k in ('A', 'B', 'a')], expected, rtol=1e-5)
            self.assertLess(result['rmse'], .01 / unit)
        self.assertFalse(fit_curve(x[:7], y[:7], model='power')['ok'])

    def test_unrestricted_a(self):
        x = np.arange(1, 101, dtype=float)
        for model in ('shifted', 'power'):
            for unit in (1, 1000):
                params = [-100 / unit, 2000 / unit, 4. if model == 'shifted' else 0., .5]
                y = curve(x, params)
                free = fit_curve(x, y, unit_scale=unit, model=model, a_bound='free')
                bounded = fit_curve(x, y, unit_scale=unit, model=model)
                self.assertTrue(free['ok'])
                self.assertAlmostEqual(free['parameters']['A'], params[0], delta=.01 / unit)
                self.assertLess(free['rmse'], .001 / unit)
                self.assertGreaterEqual(bounded['parameters']['A'], 0)
                self.assertLess(free['rmse'], bounded['rmse'])

    def test_fixed_a_recovery(self):
        x = np.arange(1, 101, dtype=float)
        for model in ('shifted', 'power'):
            for value in (84., 253., 315.):
                params = [value, 1500., 4. if model == 'shifted' else 0., .6]
                result = fit_curve(x, curve(x, params), model=model, fixed_a=value)
                self.assertTrue(result['ok'])
                self.assertTrue(result['aFixed'])
                self.assertEqual(result['parameters']['A'], value)
                self.assertLess(result['rmse'], .001)
                np.testing.assert_allclose(result['y'], curve(result['x'], params), atol=.001)

    def test_fixed_core_scope(self):
        rows = [dict(coreExitMs=1000, participant='001', n=n, countedAsTrial=True, phase='practice', condition=c,
                     source='test.csv', line=n+1, attempt=n, errorType='none', region='none',
                     coreMtMs=dict(MT=float(curve(n, [a, 1500., .6])), ER=0, TPe=2),
                     mtMs=dict(MT=float(curve(n, [500., 1500., .6])), ER=0, TPe=2))
                for c, a in [('C1', 84.), ('C2', 253.), ('C3', 315.)] for n in range(1, 41)]
        options = dict(scope='coreMtMs', phase='practice', mode='mean', bin=10,
                       participants=['001'], conditions=['C1', 'C2', 'C3'], exclude=False,
                       curveModel='power', aBound='fixed_core', mtOutlier='none')
        result = analyze(rows, options)
        self.assertEqual([f['parameters']['A'] for f in result['fits']], [84., 253., 315.])
        self.assertTrue(all(f['aFixed'] for f in result['fits']))
        self.assertTrue(all(not f['aFixed'] for f in result['inverseFits']))
        for scope in ('coreMtMs', 'mtMs'):
            for method in ('curve3sd', 'curve1_5sd'):
                with patch('analysis.fit_curve', return_value=dict(ok=False)) as mock:
                    mt_outliers(rows, scope, method, model='power', a_bound='fixed_core')
                expected = [84., 253., 315.] if scope == 'coreMtMs' else [None]*3
                self.assertEqual([c.kwargs['fixed_a'] for c in mock.call_args_list], expected)
        options['scope'] = 'mtMs'
        result = analyze(rows, options)
        self.assertTrue(all(not f['aFixed'] for f in result['fits'] + result['inverseFits']))
        self.assertAlmostEqual(result['fits'][0]['parameters']['A'], 500., places=2)

    def test_selected_model_propagation(self):
        rows = [dict(coreExitMs=1000, participant='001', n=n, countedAsTrial=True, phase='practice', condition='C1',
                     source='test.csv', line=n+1, attempt=1, errorType='none', region='none',
                     coreMtMs=dict(MT=float(curve(n, [300., 1500., .6])), ER=0, TPe=2)) for n in range(1, 41)]
        options = dict(scope='coreMtMs', phase='practice', mode='individual', bin=10,
                       participants=['001'], conditions=['C1'], exclude=False, curveModel='power', aBound='free')
        for method in ('curve3sd', 'curve1_5sd'):
            options['mtOutlier'] = method
            with patch('analysis.fit_curve', wraps=fit_curve) as mock:
                result = analyze(rows, options)
                self.assertEqual(mock.call_count, 3)
                self.assertTrue(all(call.kwargs['model'] == 'power' for call in mock.call_args_list))
                self.assertTrue(all(call.kwargs['a_bound'] == 'free' for call in mock.call_args_list))
                self.assertEqual(mock.call_args_list[-1].kwargs['unit_scale'], 1000)
                self.assertEqual(result['fits'][0]['parameters']['E'], 0)

    def test_inverse_curve_units(self):
        x = np.arange(1, 101, dtype=float)
        y = curve(x, [.01, .05, 4, .6])
        result = fit_curve(x, y, unit_scale=1000)
        self.assertTrue(result['ok'])
        self.assertLess(result['rmse'], 1e-7)
        self.assertGreater(result['r2'], .99999)
        p = result['parameters']
        np.testing.assert_allclose(curve(x, [p[k] for k in ('A', 'B', 'E', 'a')]), y, atol=1e-7)
        np.testing.assert_allclose(result['y'], curve(result['x'], [.01, .05, 4, .6]), atol=1e-7)

    def test_inverse_before_averaging(self):
        rows = []
        for p, tpe in [('001', 2), ('001', 4), ('002', 10), ('002', None), ('002', 0)]:
            rows.append(dict(coreExitMs=1000, participant=p, n=1, countedAsTrial=True, phase='practice', condition='C1',
                             errorType='none', region='none', coreMtMs=dict(MT=100, ER=0, TPe=tpe),
                             mtMs=dict(MT=200, ER=0, TPe=tpe * 2 if tpe else tpe)))
        options = dict(scope='coreMtMs', phase='practice', mode='mean', bin=10,
                       participants=['001', '002'], conditions=['C1'], exclude=True)
        with patch('analysis.fit_curve', return_value={'ok': False, 'message': 'test'}):
            result = analyze(rows, options)
            self.assertAlmostEqual(result['inverseFits'][0]['observedY'][0], ((.5 + .25) / 2 + .1) / 2)
            options['bin'] = 100
            self.assertEqual(analyze(rows, options)['inverseFits'], result['inverseFits'])
            options['scope'] = 'mtMs'
            self.assertAlmostEqual(analyze(rows, options)['inverseFits'][0]['observedY'][0], .11875)
            options['phase'] = 'post'
            self.assertEqual(analyze(rows, options)['inverseFits'], [])

    def test_inverse_selection_and_exclusion(self):
        rows = [dict(coreExitMs=1000, participant='001', n=i + 1, countedAsTrial=i != 1, phase='practice', condition='C1',
                     source='test.csv', line=i+2, attempt=i+1, errorType='none', region='none',
                     coreMtMs=dict(MT=100, ER=0, TPe=value)) for i, value in enumerate([2, 4, None])]
        options = dict(scope='coreMtMs', phase='practice', mode='individual', bin=10,
                       participants=['001'], conditions=['C1'], exclude=True)
        result = analyze(rows, options)
        self.assertEqual(result['inverseFits'][0]['observedX'], [1])
        self.assertEqual(result['inverseFits'][0]['observedY'], [.5])
        self.assertFalse(result['inverseFits'][0]['ok'])
        options['exclude'] = False
        self.assertEqual(analyze(rows, options)['inverseFits'][0]['observedY'], [.5, .25])
        options['participants'] = []
        self.assertEqual(analyze(rows, options)['inverseFits'], [])

    def test_trial_range_filters_all_outputs(self):
        rows = [dict(coreExitMs=1000, participant='001', n=n, countedAsTrial=n not in (2, 12), phase='practice', condition='C1',
                     source='test.csv', line=n+1, attempt=n, errorType='deviation', region='inside',
                     coreMtMs=dict(MT=n*100, ER=1, TPe=n)) for n in range(1, 21)]
        options = dict(scope='coreMtMs', phase='practice', mode='mean', bin=10,
                       participants=['001'], conditions=['C1'], exclude=True, trialStart=11, trialEnd=20)
        result = analyze(rows, options)
        self.assertEqual(result['selected'], 10)
        self.assertEqual(result['included'], 9)
        self.assertEqual([r['n'] for r in result['excluded']], [12])
        self.assertEqual(result['regions']['inside'], 9)
        self.assertAlmostEqual(result['summary'][0]['MT'], (sum(range(11,21))-12)*100/9)
        for fit in (result['fits'][0], result['inverseFits'][0]):
            self.assertEqual(fit['observedX'], [11,13,14,15,16,17,18,19,20])
        self.assertEqual(result['series'][0]['x'], [15.5])
        options.update(trialStart=15, trialEnd=16)
        short = analyze(rows, options)
        self.assertEqual(short['series'][0]['x'], [15.5])
        self.assertFalse(short['fits'][0]['ok'])
        self.assertFalse(short['inverseFits'][0]['ok'])
        options.update(trialStart=30, trialEnd=40)
        empty = analyze(rows, options)
        self.assertEqual(empty['included'], 0)
        self.assertEqual(empty['fits'], [])
        self.assertEqual(empty['inverseFits'], [])
        self.assertEqual(empty['summary'], [])

    def test_trial_range_validation(self):
        self.assertEqual(trial_range({}), (1, None))
        self.assertEqual(trial_range(dict(trialStart=100, trialEnd=100)), (100,100))
        for start,end in [(0,10), (1,0), (10,5), (1.5,10), (1,10.5), (True,10), (1,False)]:
            with self.subTest(start=start,end=end), self.assertRaises(ValueError):
                trial_range(dict(trialStart=start,trialEnd=end))

    def test_partial_range_preserves_bin_boundaries(self):
        rows = [dict(coreExitMs=1000, participant=p, n=n, countedAsTrial=True, phase='post', condition='C1',
                     errorType='none', region='none', coreMtMs=dict(MT=n, ER=0, TPe=n))
                for p in ('001','002') for n in range(1,31)]
        options = dict(scope='coreMtMs', phase='post', mode='mean', bin=10,
                       participants=['001','002'], conditions=['C1'], exclude=False, trialStart=8, trialEnd=13)
        result=analyze(rows, options)
        self.assertEqual(result['included'], 12)
        self.assertEqual(result['series'][0]['x'], [9,12])
        self.assertEqual(result['series'][0]['MT'], [9,12])
        options['trialEnd']=None
        self.assertEqual(analyze(rows,options)['included'],46)

    def test_boundary_windows_are_optional_and_not_double_counted(self):
        rows = [dict(coreExitMs=1000, participant='001', n=n, countedAsTrial=n != 100, phase='post', condition='C1',
                     source='test.csv', line=n+1, attempt=n, errorType='none', region='none',
                     coreMtMs=dict(MT=n, ER=0, TPe=1)) for n in range(1, 311)]
        options = dict(scope='coreMtMs', phase='post', mode='individual', bin=10,
                       participants=['001'], conditions=['C1'], exclude=True,
                       excludeBoundaryTrials=True, trialStart=1, trialEnd=None)
        result = analyze(rows, options)
        self.assertEqual(result['selected'], 310)
        self.assertEqual(result['included'], 280)
        self.assertEqual(len(result['excluded']), 30)
        self.assertEqual(result['summary'][0]['rows'], 280)
        overlap = next(row for row in result['excluded'] if row['n'] == 100)
        self.assertEqual(overlap['reason'], 'countedAsTrial=false / 100・200・300試行周辺10試行')
        options['excludeBoundaryTrials'] = False
        kept = analyze(rows, options)
        self.assertEqual(kept['included'], 309)
        self.assertEqual(len(kept['excluded']), 1)
        options.update(excludeBoundaryTrials=True, trialStart=100, trialEnd=200)
        partial = analyze(rows, options)
        self.assertEqual(partial['selected'], 101)
        self.assertEqual(partial['included'], 90)
        self.assertEqual(len(partial['excluded']), 11)

    def test_trial_number_mt_outlier_uses_three_sample_sd(self):
        rows = []
        for i in range(12):
            mt = 1000 if i == 11 else 100
            rows.append(dict(coreExitMs=1000, participant=f'{i:03}', n=1, countedAsTrial=True, phase='post', condition='C1',
                             source='test.csv', line=i+2, attempt=1, errorType='none', region='none',
                             coreMtMs=dict(MT=mt, ER=0, TPe=1)))
        found = mt_outliers(rows, 'coreMtMs', 'trial3sd')
        self.assertEqual([row['participant'] for row in rows if id(row) in found], ['011'])
        options = dict(scope='coreMtMs', phase='post', mode='mean', bin=10,
                       participants=[row['participant'] for row in rows], conditions=['C1'], exclude=False,
                       mtOutlier='trial3sd')
        result = analyze(rows, options)
        self.assertEqual(result['included'], 11)
        self.assertEqual(result['excluded'][0]['reason'], '同一試行番号MTが平均±3SD超過')
        self.assertEqual(result['summary'][0]['ER'], 0)

    def test_trial_one_half_sd(self):
        rows = [dict(coreExitMs=1000, participant=str(i), n=1, phase='post', condition='C1', countedAsTrial=True,
                     source='test.csv', line=i+2, attempt=1, errorType='none', region='none',
                     coreMtMs=dict(MT=mt, ER=0, TPe=1)) for i, mt in enumerate([100, 100, 100, 200])]
        self.assertEqual(mt_outliers(rows, 'coreMtMs', 'trial1_5sd'), set())
        rows.append(dict(rows[0], participant='4'))
        self.assertEqual(mt_outliers(rows, 'coreMtMs', 'trial1_5sd'), {id(rows[3])})
        self.assertEqual(mt_outliers(rows, 'coreMtMs', 'trial3sd'), set())
        options = dict(scope='coreMtMs', phase='post', mode='mean', bin=10,
                       participants=[r['participant'] for r in rows], conditions=['C1'], exclude=False,
                       mtOutlier='trial1_5sd')
        result = analyze(rows, options)
        self.assertEqual(result['included'], 4)
        self.assertEqual(result['excluded'][0]['reason'], '同一試行番号MTが平均±1.5SD超過')

    def test_residual_one_half_sd(self):
        rows = [dict(coreExitMs=1000, participant='001', n=i+1, condition='C1',
                     coreMtMs=dict(MT=mt)) for i, mt in enumerate([100]*7 + [200])]
        fit = dict(ok=True, parameters=dict(A=100., B=0., E=0., a=1.))
        with patch('analysis.fit_curve', return_value=fit) as mock:
            self.assertEqual(mt_outliers(rows, 'coreMtMs', 'curve1_5sd'), {id(rows[-1])})
            self.assertEqual(mock.call_count, 1)
            self.assertEqual(mt_outliers(rows, 'coreMtMs', 'curve3sd'), set())

    def test_learning_curve_residual_mt_outlier(self):
        rows = []
        for n in range(1, 41):
            mt = float(curve(n, [300, 1500, 4, .6])) + (5000 if n == 20 else 0)
            rows.append(dict(coreExitMs=1000, participant='001', n=n, countedAsTrial=True, phase='practice', condition='C1',
                             source='test.csv', line=n+1, attempt=1, errorType='none', region='none',
                             coreMtMs=dict(MT=mt, ER=0, TPe=1)))
        found = mt_outliers(rows, 'coreMtMs', 'curve3sd')
        self.assertEqual([row['n'] for row in rows if id(row) in found], [20])
        options = dict(scope='coreMtMs', phase='practice', mode='individual', bin=10,
                       participants=['001'], conditions=['C1'], exclude=False, mtOutlier='curve3sd')
        result = analyze(rows, options)
        self.assertEqual(result['included'], 39)
        self.assertEqual(result['excluded'][0]['reason'], '習熟曲線MT残差が平均±3SD超過')
        self.assertNotIn(20, result['fits'][0]['observedX'])


class TrajectoryTests(unittest.TestCase):
    def test_full_speed_profile(self):
        from analysis import speed_profile, task_geometry
        _, origin, direction, normal = task_geometry(100, 20)
        start = origin - 100 * direction
        coords = [start + 3 * (along * direction + across * normal) for along, across in
                  [(-20, 0), (5, 99), (20, 0), (50, 40), (30, 40), (-10, 40), (-20, 40), (20, 40)]]
        row = dict(amplitude=100, width=20, coreExitMs=None,
                   trajectory=np.column_stack(([0, 10, 10, 30, 50, 60, 100, 110], coords)),
                   deviationTimes=[(6, 15), (34, 45), (30, 30), (72, 85), (120, 130)])
        result = speed_profile(row)
        self.assertIsNone(result['issue'])
        np.testing.assert_allclose(result['x'], [0, 20, 20, 50, 50, 30, 30, 0, np.nan, 0, 20], atol=1e-8)
        np.testing.assert_allclose(result['speed'], [12000, 12000, 7500, 7500, 3000, 3000, 12000, 12000,
                                                     np.nan, 12000, 12000])
        np.testing.assert_allclose(result['bands'], [[4, 27.5], [35, 46], [50, 50]])
        def profile(along):
            pts = np.array([origin + v * direction for v in along])
            return speed_profile(dict(row, trajectory=np.column_stack((np.arange(len(pts))*100, pts))))
        np.testing.assert_allclose(profile([-130, 230, 80])['x'], [0, 100, np.nan, 100, 60])
        np.testing.assert_allclose(profile([-100, 0, 100, 200])['x'], [0, 100/3, 100/3, 200/3, 200/3, 100], atol=1e-8)
        np.testing.assert_allclose(profile([50, 50])['speed'], [0, 0])
        for invalid in [profile([-130, -110]), profile([50]), speed_profile(dict(row, width=0))]:
            self.assertTrue(invalid['issue'])
            self.assertEqual(invalid['x'], [])

    def test_progress_bin_mean(self):
        from analysis import bin_speeds, following_mean
        progress = np.array([-1., 1.5, .5, .5, .5])
        first = bin_speeds(progress, np.array([2.5, 2., 1., 1.]), np.array([10., 20., 0., 8.]))
        np.testing.assert_allclose(first[:2], [(10 + 20 + 8) / 4, (5 + 20) / 1.5])
        self.assertTrue(np.isnan(first[2:]).all())
        second = bin_speeds(np.array([1., 1., 2.]), np.array([3., 1.]), np.array([0., 12.]))
        mean, counts = following_mean([{'bins': first}, {'bins': second}, {'issue': 'missing'}])
        np.testing.assert_array_equal(counts[:3], [1, 2, 0])
        np.testing.assert_allclose(mean[:2], [first[0], (first[1] + 3) / 2])
        self.assertTrue(np.isnan(mean[2:]).all())
        boundary = bin_speeds(np.array([100., 100.]), np.array([2.]), np.array([7.]))
        self.assertEqual(boundary[-1], 7.)
        self.assertTrue(np.isnan(boundary[:-1]).all())

    def test_speed_pages(self):
        import app
        import base64
        import struct
        from collections import OrderedDict
        _, start, direction, _ = app.task_geometry(100, 20)
        points = np.column_stack(([0, 100], [start - 101*direction, start + 201*direction]))
        rows = [dict(participant='001', source='session.csv', line=i+2, n=max(1,i), attempt=str(i+1),
                     startedAtIso=f'2026-10-01T12:00:{i:02}Z', phase='practice' if i<9 else 'post',
                     condition='C1' if i<9 else 'C2', success=i!=1, countedAsTrial=i!=1,
                     errorType='deviation' if i==8 else 'none', deviationTimes=[(10, 30), (60, 70)] if i<8 or i==10 else [],
                     amplitude=100, width=20, experimentMode='main', trajectory=points)
                for i in range(11)]
        rows[1]['trajectory'] = points[:1]
        data = dict(participant='001', phase='practice', revision=app.REVISION)
        with patch.object(app, 'ROWS', [dict(rows[0], participant='002', deviationTimes=[]), *reversed(rows)]), \
                patch.object(app, 'RESULTS', OrderedDict()):
            with patch.object(app, 'plot_speed', return_value=b'example'):
                first = app.speed_page(data)
                self.assertEqual((first['total'], len(first['cards']), len(first['pages'])), (8, 6, 2))
                card = first['cards'][0]
                self.assertEqual((card['events'], card['located']), (2, 2))
                self.assertEqual([r['attempt'] for r in card['series']], ['1','2','3','4','5','6'])
                self.assertTrue(card['series'][1]['issue'])
                self.assertEqual(card['series'][0]['trial'], card['series'][1]['trial'])
                second = app.speed_page(dict(data, page=2))
                self.assertEqual([r['phase'] for r in second['cards'][0]['series']], ['practice']*3 + ['post']*2)
                self.assertEqual(len(second['cards'][1]['series']), 4)
                mean_page = app.speed_page(data, with_mean=True)
                anchor = mean_page['cards'][0]['anchor']
                first_row, followers = app.replay_window(dict(data, anchor=anchor, criterion='deviation'))
                self.assertEqual([r['attempt'] for r in [first_row, *followers]], [r['attempt'] for r in card['series']])
                self.assertEqual(mean_page['cards'][0]['counts'], [4]*100)
                self.assertNotIn('counts', card)
            rendered = app.speed_page(dict(data, page=2), with_mean=True)
            names, images = app.RESULTS[rendered['token']]
            for card in rendered['cards']:
                self.assertEqual(card['counts'], [len(card['series'])-1]*100)
                self.assertIn('mean_1pct', names['profileNames'][card['key']])
                self.assertEqual(base64.b64decode(card['image']), images[card['key']])
            self.assertEqual(app.speed_page(dict(data, phase='post'), with_mean=True)['cards'][0]['counts'], [0]*100)
            last = app.speed_page(dict(data, phase='post'))
            only = last['cards'][0]
            self.assertEqual([r['attempt'] for r in only['series']], ['11'])
            names, images = app.RESULTS[last['token']]
            self.assertIn('N10_attempt11_line12_next0', names['profileNames'][only['key']])
            png = base64.b64decode(only['image'])
            self.assertEqual(png, images[only['key']])
            self.assertEqual(struct.unpack('>II',png[16:24]), (1600, 1000))
            self.assertEqual(app.speed_page(dict(data, participant='002'))['cards'], [])
            rows[-1]['trajectory'] = points[:1]
            missing = app.speed_page(dict(data, phase='post'))
            self.assertIsNone(missing['cards'][0]['image'])
            self.assertIsNone(missing['token'])
            for changes in [dict(page=3), dict(page=0), dict(page=True), dict(phase='other'),
                            dict(participant='999'), dict(revision='old')]:
                with self.assertRaises(ValueError):
                    app.speed_page(data | changes)

    def test_replay_windows(self):
        import app
        points = np.array([[0, 10, 20], [10, 12, 22], [10, 14, 24], [30, 20, 30]])
        rows = [dict(participant='001', source='session.csv', line=i+1,
                     startedAtIso=f'2026-10-01T12:00:0{i}Z', n=n, attempt=str(i),
                     phase='practice' if i < 5 else 'post', condition='C1' if i < 5 else 'C2',
                     success=i not in (1, 3, 7, 8), countedAsTrial=i != 3, errorType='none',
                     deviationTimes=[(10, 20)] if i in (2, 3) else [],
                     amplitude=675, width=70, experimentMode='main',
                     mtMs={'MT': None if i in (3, 6) else 50}, coreMtMs={'MT': None},
                     trajectory=np.empty((0, 3)) if i == 6 else points)
                for i, n in enumerate([1, 2, 3, 3, 1, 2, 3, 4], 1)]
        rows = [dict(rows[0], participant='002'), *reversed(rows)]
        data = dict(revision=app.REVISION, participant='001', criterion='failure')
        with patch.object(app, 'ROWS', rows):
            anchors = app.replay_catalog(data)['anchors']
            self.assertEqual([(r['attempt'], r['following']) for r in anchors],
                             [('1', 5), ('3', 5), ('7', 1), ('8', 0)])
            clip = app.replay_clip(dict(data, anchor=anchors[0]['id']))
            sequence = [clip['origin'], *clip['trials']]
            self.assertEqual([r['attempt'] for r in sequence], ['1', '2', '3', '4', '5', '6'])
            self.assertEqual(clip['origin']['points'], [[0, 10, 20], [10, 14, 24], [30, 20, 30]])
            self.assertEqual(clip['origin']['geometry']['width'], 70)
            self.assertEqual(clip['origin']['span'], 50)
            retry = clip['trials'][1]
            self.assertEqual(retry['points'], [[0, 10, 20], [10, 14, 24], [30, 20, 30]])
            self.assertFalse(retry['counted'])
            self.assertEqual(retry['span'], 30)
            self.assertEqual(clip['trials'][0]['span'], 50)
            self.assertEqual(clip['trials'][-1]['span'], 0)
            self.assertEqual(clip['trials'][-1]['phase'], 'post')
            last_clip = app.replay_clip(dict(data, anchor=anchors[-1]['id']))
            self.assertEqual(last_clip['origin']['attempt'], '8')
            self.assertTrue(last_clip['origin']['points'])
            self.assertEqual(last_clip['trials'], [])
            events = app.replay_catalog(dict(data, criterion='deviation'))['anchors']
            self.assertEqual([(r['attempt'], r['success']) for r in events], [('2', True), ('3', False)])
            deviation = app.replay_clip(dict(data, criterion='deviation', anchor=events[0]['id']))
            self.assertTrue(deviation['origin']['success'])
            self.assertEqual(deviation['origin']['events'], [(10, 20)])
            self.assertFalse(deviation['trials'][0]['success'])
            for changes in [dict(participant='002'), dict(criterion='deviation'), dict(revision='old')]:
                with self.assertRaises(ValueError):
                    app.replay_clip(dict(data, anchor=anchors[0]['id']) | changes)
            rows[1]['startedAtIso'] = 'missing'
            self.assertTrue(app.replay_catalog(data)['note'])
            rows[1]['source'] = 'second.csv'
            with self.assertRaises(ValueError):
                app.replay_catalog(data)

    def test_save_replay(self):
        import app
        import io
        import tempfile
        from pathlib import Path
        origin = dict(participant='001', phase='practice', condition='C2', n=12, attempt='14')
        header = bytes.fromhex('000000186674797069736f6d')
        with tempfile.TemporaryDirectory() as folder, patch.object(app, 'ROOT', Path(folder)), \
                patch.object(app, 'replay_window', return_value=(origin, [origin])):
            data = dict(criterion='failure')
            path = Path(app.save_replay(data, 'video/mp4', io.BytesIO(header), len(header))['path'])
            self.assertIn('P001_failure_practice_C2_N12_attempt14_with-origin_next1_', path.name)
            self.assertEqual(path.read_bytes(), header)
            with self.assertRaises(ValueError):
                app.save_replay(data, 'video/mp4', io.BytesIO(header), len(header) + 1)
            with self.assertRaises(ValueError):
                app.save_replay(data, 'video/quicktime', io.BytesIO(header), len(header))
            self.assertEqual(list(path.parent.iterdir()), [path])
            mov_header = header[:8] + b'qt  '
            with patch.object(app, 'replay_window', return_value=(origin, [])):
                mov = Path(app.save_replay(data, 'video/quicktime', io.BytesIO(mov_header), len(mov_header))['path'])
            self.assertIn('with-origin_next0_', mov.name)
            self.assertEqual((mov.suffix, mov.read_bytes()), ('.mov', mov_header))

    def test_task_geometry(self):
        from app import task_geometry
        size, origin, direction, normal = task_geometry(675, 70)
        np.testing.assert_allclose(size, [2560, 1440])
        np.testing.assert_allclose(origin + direction * 337.5, [1280, 720])
        self.assertAlmostEqual(float(direction @ normal), 0)
        self.assertAlmostEqual(origin[1], 888.75)
        with self.assertRaises(ValueError):
            task_geometry(None, 70)

    def test_trajectory_selection(self):
        import app
        import struct
        points = np.array([[0, 500, 800], [10, 510, 790]])
        rows = [dict(participant='001', condition='C1', phase='practice', n=n, attempt=str(i + 1),
                     success=False, countedAsTrial=False, coreExitMs=None, errorType='deviation',
                     source='synthetic.csv', line=i+2, amplitude=675, width=70, experimentMode='main',
                     trajectory=points, coreTrajectory=None) for i, n in enumerate([1, 1, 10, 11])]
        data = dict(revision=app.REVISION, participant='001', condition='C1', phase='practice',
                    block=1, scope='full', ids=[0, 1, 2])
        with patch.object(app, 'ROWS', rows):
            catalog = app.trajectory_catalog(data)['rows']
            self.assertEqual([r['n'] for r in catalog], [1, 1, 10, 11])
            self.assertFalse(catalog[0]['counted'])
            png, missing = app.plot_trajectory(data)
            self.assertEqual(struct.unpack('>II', png[16:24]), (1600, 1000))
            self.assertEqual(missing, [])
            _, missing = app.plot_trajectory(dict(data, scope='core'))
            self.assertEqual(len(missing), 3)
            for change in [dict(ids=[3]), dict(ids=[]), dict(ids=[0, 0]), dict(block=2),
                           dict(scope='bad'), dict(revision='old')]:
                with self.assertRaises(ValueError):
                    app.plot_trajectory(dict(data, **change))

    def test_load_trajectory(self):
        import csv
        import json
        import tempfile
        from pathlib import Path
        from analysis import load_rows
        raw = dict(participantId='001', phase='practice', conditionId='C1', trialInCondition='1',
                   attemptNumber='1', success='false', countedAsTrial='false', mtMs='20', coreMtMs='10',
                   coreEntryMs='5', coreExitMs='15', errorType='none', startedAtIso='synthetic',
                   amplitude='675', width='70', deviationEvents='[]',
                   trajectory=json.dumps([dict(t=0, x=0, y=0), dict(t=10, x=10, y=10),
                                          dict(t=10, x=12, y=12), dict(t=20, x=20, y=20)]))
        with tempfile.TemporaryDirectory() as folder:
            with (Path(folder) / 'synthetic.csv').open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=raw.keys())
                writer.writeheader()
                writer.writerow(raw)
                for n, changes in enumerate([{}, dict(coreExitMs=''), dict(coreExitMs='', trajectory='[]')], 2):
                    writer.writerow(dict(raw, errorType='near_goal_pointerup', countedAsTrial='true',
                                         attemptNumber=str(n), mtMs='90', **changes))
            row, passed, unfinished, empty = load_rows(folder)
        for release in (passed, unfinished, empty):
            self.assertEqual([release[scope]['ER'] for scope in ('coreMtMs', 'mtMs')], [1, 1])
            self.assertEqual(release['errorType'], 'near_goal_pointerup')
        self.assertEqual(passed['mtMs']['MT'], 20)
        self.assertEqual(passed['coreMtMs']['MT'], 10)
        self.assertEqual(unfinished['coreMtMs']['MT'], 15)
        self.assertIsNone(unfinished['coreExitMs'])
        self.assertEqual(unfinished['coreTrajectory'][-1, 0], 20)
        self.assertAlmostEqual(unfinished['coreMtMs']['TPe'], trajectory_metrics(unfinished['coreTrajectory'], 15))
        self.assertIsNone(empty['coreMtMs']['MT'])
        self.assertIsNone(empty['mtMs']['MT'])
        opts = dict(scope='coreMtMs', phase='practice', mode='mean', bin=10, exclude=True,
                    participants=['001'], conditions=['C1'])
        result = analyze([passed, unfinished, empty], opts)
        self.assertEqual((result['errorCount'], result['erIncluded'], result['included']), (3, 3, 3))
        self.assertEqual(row['participant'], '001')
        self.assertEqual(len(row['trajectory']), 4)
        np.testing.assert_allclose(row['coreTrajectory'], [[5, 6, 6], [10, 12, 12], [15, 16, 16]])


class BreakTests(unittest.TestCase):
    def test_c2_c3_weighting(self):
        data = [('001', 1, 100, 0), ('001', 1, 300, 0), ('002', 1, 400, 0),
                ('003', 1, 900, 0), ('002', 2, 500, 1), ('003', 2, 700, 0), ('004', 1, 9000, 0)]
        rows = [dict(participant=p, condition={'003':'C3', '004':'C1'}.get(p, 'C2'), phase='practice',
                     n=n, countedAsTrial=True, coreExitMs=1000, source='sample', line=i+1,
                     attempt=i+1, errorType='deviation' if er else 'none', region='inside' if er else 'none',
                     coreMtMs=dict(MT=mt, TPe=1, ER=er, We=1))
                for i,(p,n,mt,er) in enumerate(data)]
        options = dict(scope='coreMtMs', phase='practice', mode='mean', bin=10, exclude=True,
                       excludeDeviation=True, participants=['001','002','003','004'], conditions=['C1','C2','C3'])
        obs = []
        result = analyze(rows, options, include_fits=False, observations=obs,
                         observation_metric='MT', include_c2_c3=True)
        self.assertEqual([o['condition'] for o in obs], ['C1', 'C2', 'C3', 'C2+C3'])
        self.assertEqual(obs[-1]['observedY'], [500, 700])
        self.assertEqual(result['included'], 6)
        self.assertEqual(len(result['summary']), 3)
        obs.clear()
        analyze(rows, dict(options, conditions=['C1','C2']), include_fits=False,
                observations=obs, observation_metric='MT', include_c2_c3=True)
        self.assertEqual([o['condition'] for o in obs], ['C1', 'C2'])

        for row, tpe in zip(rows, [2, 4, 8, 10, 5, None, 1]):
            row['coreMtMs']['TPe'] = tpe
        inverse = dict(options, regressionMetric='1/TPe', trialStart=1, trialEnd=400,
                       mtOutlier='none', excludeBoundaryTrials=False)
        fits = br.analyze_breaks(rows, inverse)['regressionFits']['M1']
        self.assertEqual(fits[1]['observedY'], [.25])
        self.assertEqual(fits[-1]['observedX'], [1])
        self.assertAlmostEqual(fits[-1]['observedY'][0], (.375 + .125 + .1) / 3)

    def test_inverse_break_units(self):
        n = np.arange(1, 401)
        y = br.predict(n, br.MODELS[4], [.03, .02, .01, .4, .2])
        fits, diag = br.compare(dict(observedX=n, observedY=y), unit_scale=1000)
        self.assertLess(fits['M5']['cv'], 1e-7)
        np.testing.assert_allclose(fits['M5']['params'], [.03, .02, .01, .4, .2], atol=1e-6)
        for item in fits.values():
            err = np.array(item['y']) - y
            self.assertAlmostEqual(item['rmse'], np.sqrt(np.mean(err**2)))
            self.assertLess(item['rmse'], .01)
        residual = (y - fits['M1']['y'])[100:].reshape(3, 100).mean(axis=0)
        np.testing.assert_allclose(diag[0]['residual'], residual)
        for shape, curve in diag[0]['curves'].items():
            diff = curve['d'] * br.recovery(np.arange(100), shape, curve['f']) - residual
            self.assertAlmostEqual(curve['rmse'], np.sqrt(np.mean(diff**2)))

    def test_resets(self):
        n = np.array([1, 100, 101, 102, 200, 201, 301, 303])
        self.assertEqual(len(set(br.MODELS)), 20)
        for model in br.MODELS[2:]:
            p = [100, 200, .002, .3, .2]
            baseline = br.predict(n, (model[0], 'none', ''), p)
            diff = br.predict(n, model, p) - baseline
            scale = baseline if model[1] == 'mul' else baseline - 100 if model[1] == 'remaining' else np.ones(len(n))
            np.testing.assert_allclose(diff[:2], 0)
            np.testing.assert_allclose((diff / scale)[[2, 5, 6]], .3)
            self.assertLess(diff[3], diff[2])

    def test_step(self):
        k = np.tile(np.arange(100), 3)
        scale = np.arange(1, 301)
        d, f = br.step_params(k, scale * (k < 7) * .4, scale)
        self.assertEqual(f, 7)
        self.assertAlmostEqual(d, .4)

    def test_folds(self):
        n = np.arange(1, 401)
        y = br.predict(n, br.MODELS[2], [650, 350, .03, 120, .2])
        with patch.object(br, 'fit_models', wraps=br.fit_models) as fit:
            results, diag = br.compare(dict(observedX=n.tolist(), observedY=y.tolist()))
        for i, call in enumerate(fit.call_args_list[1:], 1):
            np.testing.assert_array_equal(call.args[0], n[(n-1)//100 != i])
        self.assertEqual(fit.call_count, 4)
        self.assertEqual(diag[0]['count'], [3] * 100)
        self.assertLess(results['M3']['cv'], 1e-5)
        self.assertEqual(list(results), [f'M{i}' for i in range(1, 21)])


if __name__ == '__main__':
    unittest.main()
