"""Visualize the saved fictional line comparisons and whole-payment review."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'results.json').read_text())
colors={'matched':'#14646a','difference':'#9b3b36','unknown':'#775319','blocked':'#9b3b36','ready_for_review':'#14646a'}
names={'matched':'Match','difference':'Difference','unknown':'Unknown','blocked':'Blocked','ready_for_review':'Ready for review'}
fig,ax=plt.subplots(figsize=(10,5.2),layout='constrained')
ax.set(xlim=(-.65,3),ylim=(-.8,6.2));ax.axis('off')
for x,label in enumerate(['Line 1 comparison','Line 2 comparison','Whole-payment review']):
    ax.text(x+.43,5.8,label,ha='center',weight='bold',fontsize=11)
for i,payment in enumerate(data['payments']):
    y=5-i
    ax.text(-.15,y,payment['payment'],ha='right',va='center',fontsize=12,weight='bold')
    states=[line['comparison'] for line in payment['lines']]+[payment['review_state']]
    for x,state in enumerate(states):
        ax.add_patch(FancyBboxPatch((x,y-.27),.86,.54,boxstyle='round,pad=.02',facecolor=colors[state],edgecolor='none'))
        ax.text(x+.43,y,names[state],color='white',va='center',ha='center',fontsize=10,weight='bold')
ax.text(-.6,6.6,'Line agreement and payment readiness answer different questions',fontsize=14,weight='bold')
ax.text(-.6,-.65,'Fictional examples · P5 lacks cancellation evidence. Ready means ready for review, not bank confirmation.',fontsize=10)
dest=ROOT/'figures';dest.mkdir(exist_ok=True)
fig.savefig(dest/'payment-review.png',dpi=160,bbox_inches='tight')
plt.close(fig)
