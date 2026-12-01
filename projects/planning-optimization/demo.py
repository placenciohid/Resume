"""Fictional product-mix LP, constraint audit and local capacity sensitivity.

Run with the pinned optional analysis environment. The inputs and outputs are
independent of the professional planning model described in the case study.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
import platform

import numpy as np
import scipy
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
TOL = 1e-7


def validate(model):
    products, resources = model['products'], model['resources']
    if not products or not resources:
        raise ValueError('Products and resources are required')
    if len({p['id'] for p in products}) != len(products):
        raise ValueError('Product IDs must be unique')
    if len({r['id'] for r in resources}) != len(resources):
        raise ValueError('Resource IDs must be unique')
    values = []
    for product in products:
        values.extend([product['contribution_usd_per_tonne'], product['max_demand_tonnes']])
    for resource in resources:
        if len(resource['coefficients']) != len(products):
            raise ValueError('Each resource needs one coefficient per product')
        values.extend([resource['capacity'], *resource['coefficients']])
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('Inputs must be finite and nonnegative')


def clean(value):
    return round(float(value), 6)


def audit_plan(model, tonnes):
    """Recompute feasibility and objective independently of solver diagnostics."""
    validate(model)
    if len(tonnes) != len(model['products']) or any(not math.isfinite(t) for t in tonnes):
        raise ValueError('Supply one finite quantity per product')
    violations, rows = [], []
    for product, quantity in zip(model['products'], tonnes):
        if quantity < -TOL or quantity > product['max_demand_tonnes'] + TOL:
            violations.append(product['id'] + ': outside nonnegative demand bounds')
    for resource in model['resources']:
        used = sum(a*x for a, x in zip(resource['coefficients'], tonnes))
        slack = resource['capacity'] - used
        rows.append({'resource': resource['id'], 'used': clean(used),
                     'capacity': resource['capacity'], 'slack': clean(slack),
                     'binding': bool(abs(slack) <= TOL)})
        if slack < -TOL:
            violations.append(resource['id'] + ': capacity exceeded by ' + str(clean(-slack)))
    contribution = sum(p['contribution_usd_per_tonne']*x for p, x in zip(model['products'], tonnes))
    return {'feasible': not violations, 'tonnes': dict(zip((p['id'] for p in model['products']), map(clean, tonnes))),
            'contribution_usd': clean(contribution), 'resources': rows, 'violations': violations}


def solve(model, minimum_tonnes=None):
    validate(model)
    products, resources = model['products'], model['resources']
    lower = [0]*len(products) if minimum_tonnes is None else minimum_tonnes
    if len(lower) != len(products) or any(not math.isfinite(v) or v < 0 for v in lower):
        raise ValueError('Minimum quantities must be finite, nonnegative and match the products')
    if any(lo > p['max_demand_tonnes'] for lo, p in zip(lower, products)):
        return {'status': 'infeasible', 'plan': None, 'capacity_marginals_usd': None}
    result = linprog(
        c=[-p['contribution_usd_per_tonne'] for p in products],
        A_ub=[r['coefficients'] for r in resources],
        b_ub=[r['capacity'] for r in resources],
        bounds=[(lo, p['max_demand_tonnes']) for lo, p in zip(lower, products)],
        method='highs',
    )
    if result.status == 2:
        return {'status': 'infeasible', 'plan': None, 'capacity_marginals_usd': None}
    if not result.success:
        raise RuntimeError('No usable solution: ' + result.message)
    plan = audit_plan(model, result.x)
    raw_contribution = sum(p['contribution_usd_per_tonne']*float(x) for p, x in zip(products, result.x))
    if not plan['feasible'] or not math.isclose(raw_contribution, -result.fun, rel_tol=1e-9, abs_tol=TOL):
        raise RuntimeError('Independent feasibility or objective check failed')
    if any(x < lo-TOL for x, lo in zip(result.x, lower)):
        raise RuntimeError('Minimum-commitment check failed')
    # linprog minimizes negative contribution, so reverse the marginal sign.
    return {'status': 'optimal', 'plan': plan,
            'capacity_marginals_usd': {r['id']: clean(-v) for r, v in zip(resources, result.ineqlin.marginals)}}


def run(model):
    base = solve(model)
    baseline = audit_plan(model, model['baseline_tonnes'])
    if not baseline['feasible']:
        raise ValueError('The baseline comparison must itself be feasible')
    sensitivity = []
    for added_hours in (1, 3):
        changed = deepcopy(model)
        resource = next(r for r in changed['resources'] if r['id'] == 'processing_hours')
        resource['capacity'] += added_hours
        alternative = solve(changed)
        sensitivity.append({'added_processing_hours': added_hours,
                            'contribution_change_usd': clean(alternative['plan']['contribution_usd'] - base['plan']['contribution_usd']),
                            'solution': alternative})
    commitments = model['proposed_commitments_tonnes']
    return {'scope': model['description'], 'baseline': baseline, 'optimized': base,
            'improvement_over_baseline_usd': clean(base['plan']['contribution_usd'] - baseline['contribution_usd']),
            'capacity_sensitivity': sensitivity,
            'commitment_check': {'proposed_plan_audit': audit_plan(model, commitments),
                                 'solve_with_minimum_commitments': solve(model, commitments)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Refresh the saved result explicitly')
    args = parser.parse_args()
    raw = (HERE/'inputs.json').read_text(encoding='utf-8').replace('\r\n', '\n')
    report = {'input_sha256': sha256(raw.encode()).hexdigest(),
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
              'results': run(json.loads(raw))}
    target = HERE/'results.json'
    if args.write:
        target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8', newline='\n')
    else:
        saved = json.loads(target.read_text(encoding='utf-8'))
        if report['input_sha256'] != saved['input_sha256'] or report['results'] != saved['results']:
            raise AssertionError('Inputs or computed results changed; investigate before using --write')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
