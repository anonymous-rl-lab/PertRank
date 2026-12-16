"""Drawing primitives for supplemental figures."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT/'decision_study'
INK, SUB, GREY = '#203448', '#4B6278', '#738597'
TEAL, NAVY, VIOLET, ORANGE = '#087D81', '#355574', '#755496', '#B55925'
EDGE, PALE, AQUA = '#D3E0E8', '#F0F5F8', '#E2F3F1'
WIDTH = 504
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                     'axes.unicode_minus':True,'text.color':INK,
                     'savefig.facecolor':'white','svg.hashsalt':'PertRank'})

def read(name):
    return pd.read_csv(ROOT/name, float_precision='round_trip')

def number(value, places=3, signed=True):
    fmt = ('+' if signed else '') + f'.{places}f'
    return format(value, fmt).replace('-', '−')

def canvas(h):
    f=plt.figure(figsize=(WIDTH/72, h/72))
    a=f.add_axes([0,0,1,1],xlim=(0,WIDTH),ylim=(h,0))
    a.axis('off')
    return a

def text(a,x,y,s,fs=8.3,c=INK,bold=False,ha='left'):
    return a.text(x,y,s,ha=ha,va='center',fontsize=fs,color=c,
                  weight='bold' if bold else 'normal',zorder=8)

def heading(a,x,y,letter,title):
    text(a,x,y,letter,12.2,INK,True)
    text(a,x+15,y,title,9.6,INK,True)

def rule(a,x,y,x2,y2,c=EDGE,lw=.65,z=1):
    a.plot([x,x2],[y,y2],lw=lw,color=c,zorder=z,solid_capstyle='butt')

def shade(a,l,r,y,h,color=PALE,radius=0,z=0):
    if radius:
        shape=FancyBboxPatch((l,y-h/2),r-l,h,boxstyle=f'round,pad=0,rounding_size={radius}',
                             edgecolor='none',facecolor=color,zorder=z)
    else:
        shape=Rectangle((l,y-h/2),r-l,h,edgecolor='none',facecolor=color,zorder=z)
    a.add_patch(shape)

def marker(a,x,y,c,symbol='o',size=4.7,open_marker=False):
    a.plot(x,y,marker=symbol,color=c,markeredgewidth=.8 if open_marker else .45,
           markersize=size,markeredgecolor=c if open_marker else 'white',
           markerfacecolor='white' if open_marker else c,linestyle='',zorder=6)

def forest(a,x0,x1,y0,y1,limits,ticks,decimals,*,ticksize=7.7):
    lo,hi=limits
    def scale(v):
        if not lo-1e-9<=v<=hi+1e-9:
            raise ValueError(f'Point {v} is outside axis {limits}')
        return x0+(v-lo)/(hi-lo)*(x1-x0)
    for v in ticks:
        x=scale(v)
        rule(a,x,y0,x,y1,'#889CAD' if v==0 else EDGE,.85 if v==0 else .45)
        text(a,x,y1+8,number(v,decimals,False) if v!=0 else '0',ticksize,SUB,ha='center')
    rule(a,x0,y1,x1,y1,'#93A9B9',.55)
    return scale

def whisker(a,scale,y,x,lo,hi,col,symbol='o',size=4.8,open_marker=False):
    assert lo<=x<=hi,(x,lo,hi)
    rule(a,scale(lo),y,scale(hi),y,col,1.15,3)
    for v in [lo,hi]:
        rule(a,scale(v),y-2,scale(v),y+2,col,.85,4)
    marker(a,scale(x),y,col,symbol,size,open_marker)

