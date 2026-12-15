"""Plot the fictional Red account's overdue invoice lines; no credit netting."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'reporting-controls-results.json').read_text())
rows=[]
for position in data['positions']:
    account=next(a for a in position['accounts'] if a['company']=='A' and a['customer']=='Red' and a['currency']=='USD')
    rows.append((position['as_of'],float(account['gross_overdue'])))
fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained')
bars=ax.barh([r[0] for r in rows],[r[1] for r in rows],color=['#197c86','#55539b'],height=.48)
ax.invert_yaxis()
ax.set_xlim(0,1300)
for bar,(_,amount) in zip(bars,rows):
    ax.text(amount+25,bar.get_y()+bar.get_height()/2,f'${amount:,.0f}',va='center',weight='bold',fontsize=12)
ax.set_title('A later clearance does not erase an earlier balance',loc='left',fontsize=15,weight='bold',pad=22)
ax.set_xlabel('Gross overdue invoice balance (USD) · fictional company A / Red account')
ax.text(.01,-.31,'Jan 31: $1,000 line still open. Cleared Feb 10.\nFeb 28: a separate $200 line is now overdue. Credits are excluded from this view.',transform=ax.transAxes,fontsize=10)
ax.spines[['top','right','left']].set_visible(False)
ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
dest=ROOT/'figures';dest.mkdir(exist_ok=True)
fig.savefig(dest/'collections-month-end.png',dpi=160,bbox_inches='tight')
plt.close(fig)
