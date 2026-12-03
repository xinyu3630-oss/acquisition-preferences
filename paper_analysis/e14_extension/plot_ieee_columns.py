from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
import argparse,tempfile
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
OUT=a.out.resolve()
if OUT.exists():raise SystemExit('Use a new output directory.')
if ROOT.parent==OUT or ROOT.parent in OUT.parents:raise SystemExit('Choose an output directory outside the package.')
OUT.mkdir(parents=True)
ANALYSIS=ROOT.parent/'experiment/results/e14_reacher_controls_analysis_20261123'
# Export figures at their actual column width, preserving all methods and intervals.
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'ijcnn-final-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'axes.labelsize':8,
    'axes.titlesize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
methods = ['random','coverage','coverage_random_filter','coverage_speed_cap','uncertainty','density_uncertainty']
labels = ['Random','Coverage','RandomFilter','SpeedCap','Uncertainty','DWU-RBF']
colors = ['#444444','#0072B2','#009E73','#D55E00','#CC79A7','#8B6E24']
markers = ['o','s','^','D','v','P']
styles = ['-','-','--','-',':','--']
budgets = [1000,2000,3000]
summary = pd.read_csv(ANALYSIS/'summary.csv')
paired = pd.read_csv(ANALYSIS/'paired_analysis.csv')
selection = pd.read_csv(ANALYSIS/'selection_summary.csv')
figdir = OUT/'figures'
figdir.mkdir(exist_ok=True)
def legend(fig):
    h=[Line2D([],[],color=c,marker=m,ls=s,lw=1,ms=3,label=l)
       for c,m,s,l in zip(colors,markers,styles,labels)]
    fig.legend(handles=h,loc='upper center',ncol=2,frameon=False,columnspacing=1.0,handlelength=1.6)
def save(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(figdir/f'{name}.{ext}',dpi=400)
    plt.close(fig)

fig,axes=plt.subplots(2,1,figsize=(3.5,3.7),sharex=True)
fig.subplots_adjust(left=.19,right=.97,bottom=.13,top=.77,hspace=.25)
for ax,metric,factor,ylabel in zip(axes,['success','final_distance'],[100,1],['Success (%)','Final distance (m)']):
    for method,c,m,s in zip(methods,colors,markers,styles):
        d=summary[summary.method==method].set_index('budget').loc[budgets]
        ax.errorbar(budgets,d[metric+'_mean']*factor,yerr=d[metric+'_std']*factor,
                    color=c,marker=m,ls=s,lw=1,ms=3,capsize=2,elinewidth=.6)
    ax.set_ylabel(ylabel); ax.grid(axis='y',color='.9',lw=.5); ax.set_ylim(bottom=0)
axes[0].set_ylim(0,100)
axes[-1].set_xticks(budgets); axes[-1].set_xlabel('Cumulative label-use budget')
legend(fig); save(fig,'performance')

fig,axes=plt.subplots(2,1,figsize=(3.5,4.6))
fig.subplots_adjust(left=.33,right=.97,bottom=.10,top=.84,hspace=.43)
specs=[('coverage_random_filter','SC − RF'),('coverage','SC − Cov'),('random','SC − Rand')]
ticklabels=[]; ys=[]
for g,(ref,label) in enumerate(specs):
    for j,b in enumerate(budgets):
        y=10-g*4-j; ys.append(y); ticklabels.append(f'{label}  {b//1000}k')
        for ax,metric,factor in zip(axes,['success','final_distance'],[100,1]):
            r=paired[(paired.reference==ref)&(paired.comparison=='coverage_speed_cap')&(paired.budget==b)&(paired.metric==metric)].iloc[0]
            c=['#0072B2','#D55E00','#009E73'][j]
            ax.hlines(y,r.family_interval_low*factor,r.family_interval_high*factor,color=c,lw=.7)
            ax.hlines(y,r.ci95_low*factor,r.ci95_high*factor,color=c,lw=2.0)
            primary=r.inference_role=='primary'
            ax.plot(r.mean_diff*factor,y,'*' if primary else 'o',color=c,ms=7 if primary else 3)
for ax,xlabel in zip(axes,['Success difference (percentage points)','Final-distance difference (m)']):
    ax.set_yticks(ys,ticklabels); ax.tick_params(axis='y',length=0,labelsize=7)
    ax.set_xlabel(xlabel); ax.axvline(0,c='.4',ls='--',lw=.7)
    ax.grid(axis='x',color='.9',lw=.5); ax.set_ylim(-1,11)
    ax.spines['left'].set_visible(False)
fig.legend(handles=[Line2D([],[],color='.3',lw=2,label='Pointwise 95%'),
                    Line2D([],[],color='.3',lw=.7,label='Bonferroni secondary'),
                    Line2D([],[],color='.3',marker='*',ls='',label='Primary comparison')],
           loc='upper center',frameon=False,ncol=1)
save(fig,'effects')

fig,axes=plt.subplots(3,1,figsize=(3.5,4.5),sharex=True)
fig.subplots_adjust(left=.19,right=.97,bottom=.11,top=.80,hspace=.28)
for ax,metric,ylabel in zip(axes,['joint_speed','distance_to_target','selected_novelty'],['Speed (rad/s)','Goal dist. (m)','Novelty']):
    for method,c,m,s in zip(methods,colors,markers,styles):
        d=selection[selection.method==method].set_index('checkpoint').loc[budgets]
        ax.errorbar(budgets,d[metric+'_mean'],yerr=d[metric+'_std'],color=c,marker=m,ls=s,lw=1,ms=3,capsize=2,elinewidth=.6)
    ax.set_ylabel(ylabel); ax.set_ylim(bottom=0); ax.grid(axis='y',color='.9',lw=.5)
axes[-1].set_xticks(budgets); axes[-1].set_xlabel('Cumulative label-use checkpoint')
legend(fig); save(fig,'selection')

