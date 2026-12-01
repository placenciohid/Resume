"""Plot the two-product feasible region from the saved fictional inputs."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
model = json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
report = json.loads((HERE/'results.json').read_text(encoding='utf-8'))['results']
rows = [r['coefficients'] for r in model['resources']] + [[1, 0], [0, 1], [-1, 0], [0, -1]]
limits = [r['capacity'] for r in model['resources']] + [p['max_demand_tonnes'] for p in model['products']] + [0, 0]
A, b = np.array(rows, dtype=float), np.array(limits, dtype=float)
vertices = []
for first, second in combinations(range(len(b)), 2):
    pair = A[[first, second]]
    if abs(np.linalg.det(pair)) < 1e-9:
        continue
    point = np.linalg.solve(pair, b[[first, second]])
    if np.all(A@point <= b+1e-8) and not any(np.allclose(point, v) for v in vertices):
        vertices.append(point)
vertices = np.array(vertices)
center = vertices.mean(axis=0)
vertices = vertices[np.argsort(np.arctan2(vertices[:, 1]-center[1], vertices[:, 0]-center[0]))]

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
fig, ax = plt.subplots(figsize=(8.2, 5.8), layout='constrained')
ax.fill(vertices[:, 0], vertices[:, 1], color='#d4e9ed', edgecolor='#327e89', linewidth=1.5, label='Feasible plans')
x = np.linspace(0, 7, 150)
ax.plot(x, 10-x, color='#425b90', linewidth=1.5, label='Throughput: A + B ≤ 10 t')
ax.plot(x, 14-2*x, color='#b66b2b', linewidth=1.5, linestyle='--', label='Processing: 2A + B ≤ 14 h')
points = [
    (report['baseline']['tonnes'], 'o', '#425b90', 'Baseline: $540', (-105, -28)),
    (report['optimized']['plan']['tonnes'], '*', '#176447', 'Optimal: $580', (14, 10)),
    (dict(zip(['grade_a', 'grade_b'], model['proposed_commitments_tonnes'])), 'X', '#a3333d', 'Over-committed: infeasible', (-185, -30)),
]
for plan, marker, color, label, offset in points:
    a, bb = plan['grade_a'], plan['grade_b']
    ax.scatter(a, bb, marker=marker, s=145, color=color, edgecolors='white', zorder=4)
    ax.annotate(label, (a, bb), xytext=offset, textcoords='offset points', color=color,
                fontsize=11, weight='bold', bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':2})
ax.set(xlim=(-.15, 7.1), ylim=(-.15, 9.2), xlabel='Grade A (tonnes)', ylabel='Grade B (tonnes)')
ax.spines[['top', 'right']].set_visible(False)
ax.grid(alpha=.15)
ax.set_axisbelow(True)
ax.legend(loc='lower left', fontsize=9, framealpha=.97)
fig.suptitle('A better product mix within the same limits', fontsize=16, weight='bold', x=.02, ha='left')
ax.set_title('Fictional single-period inputs · demand caps: A ≤ 6 t; B ≤ 8 t', fontsize=10, loc='left', color='#526173', pad=14)
(HERE/'figures').mkdir(exist_ok=True)
fig.savefig(HERE/'figures/product-plan.png', dpi=170)
