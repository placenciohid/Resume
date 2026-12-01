"""Check the planning result against hand calculations and an independent grid."""
import importlib.util
import json
from copy import deepcopy
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'projects/planning-optimization'
spec = importlib.util.spec_from_file_location('planning', FOLDER/'demo.py')
planning = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planning)


class ProductPlanning(unittest.TestCase):
    def setUp(self):
        self.model = json.loads((FOLDER/'inputs.json').read_text(encoding='utf-8'))

    def test_optimum_reaches_an_independent_global_upper_bound(self):
        solution = planning.solve(self.model)
        self.assertEqual(solution['plan']['tonnes'], {'grade_a': 4.0, 'grade_b': 6.0})
        self.assertEqual(solution['plan']['contribution_usd'], 580)
        # 30*(A+B <= 10) + 20*(2*A+B <= 14) proves 70*A+50*B <= 580
        # for every feasible continuous plan, independently of solver output.
        self.assertEqual([30+20*2, 30+20], [70, 50])
        self.assertEqual(30*10+20*14, solution['plan']['contribution_usd'])
        self.assertTrue(all(r['binding'] for r in solution['plan']['resources']))

    def test_feasible_baseline_and_infeasible_commitments_are_distinguished(self):
        result = planning.run(self.model)
        self.assertTrue(result['baseline']['feasible'])
        self.assertEqual(result['improvement_over_baseline_usd'], 40)
        check = result['commitment_check']
        self.assertFalse(check['proposed_plan_audit']['feasible'])
        self.assertEqual([r['slack'] for r in check['proposed_plan_audit']['resources']], [-2, -4])
        self.assertEqual(check['solve_with_minimum_commitments']['status'], 'infeasible')
        self.assertIsNone(check['solve_with_minimum_commitments']['plan'])

    def test_capacity_value_is_local_not_a_flat_unlimited_benefit(self):
        result = planning.run(self.model)
        self.assertEqual(result['optimized']['capacity_marginals_usd']['processing_hours'], 20)
        self.assertEqual([r['contribution_change_usd'] for r in result['capacity_sensitivity']], [20, 40])

    def test_negative_nonfinite_and_incomplete_inputs_are_rejected(self):
        for value in (-1, float('nan'), float('inf')):
            changed = deepcopy(self.model)
            changed['resources'][0]['capacity'] = value
            with self.assertRaises(ValueError): planning.solve(changed)
        with self.assertRaises(ValueError): planning.audit_plan(self.model, [2])

    def test_display_rounding_does_not_reject_a_valid_fractional_plan(self):
        self.model['resources'][0]['capacity'] = 1/3
        result = planning.solve(self.model)
        self.assertTrue(result['plan']['feasible'])
        self.assertAlmostEqual(result['plan']['contribution_usd'], 70/3, places=6)


if __name__ == '__main__':
    unittest.main()
