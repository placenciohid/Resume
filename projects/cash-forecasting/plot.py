"""Draw the fictional forecast's complete six-window comparison."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

HERE = Path(__file__).resolve().parent
result = json.loads((HERE/'results.json').read_text(encoding='utf-8'))['results']
windows = result['windows']
x = np.arange(len(windows))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig, ax = plt.subplots(figsize=(10, 5.5), layout='constrained')
series = [('actual_known_invoice_receipts_usd', 'Actual receipts', '#26394d'),
          ('due_date_baseline_usd', 'Due-date baseline', '#aa642c'),
          ('delay_adjusted_usd', 'Delay-adjusted', '#218277')]
for offset, (key, label, color) in zip((-.25, 0, .25), series):
    ax.bar(x+offset, [float(w[key]) for w in windows], width=.23, label=label, color=color)
ax.set_xticks(x, [w['window_start'][5:]+'–'+w['window_end'][5:] for w in windows], fontsize=9)
ax.set(ylabel='USD per seven-day window', xlabel='Forecast window in 2026')
ax.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='y', alpha=.18)
ax.set_axisbelow(True)
ax.legend(loc='upper left', ncols=3, fontsize=10, frameon=False)
ax.set_ylim(0, 15900)
ax.annotate('Zero-receipt week:\nboth methods over-forecast', (3, 100), xytext=(2.0, 13200),
            fontsize=10, color='#8c3e35', bbox={'facecolor':'white','edgecolor':'none','pad':3},
            arrowprops={'arrowstyle':'->','color':'#8c3e35'})
fig.suptitle('A useful forecast review includes the misses', fontsize=16, weight='bold', x=.025, ha='left')
ax.set_title('Fictional ledger · six rolling forecasts · known open invoices only', fontsize=10, loc='left', color='#526173', pad=16)
(HERE/'figures').mkdir(exist_ok=True)
fig.savefig(HERE/'figures/cash-forecast-windows.png', dpi=170)
