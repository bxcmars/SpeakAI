"""Resolve adjacent restarts against both copies of the spoken phrase; keep intentional reference repetitions."""
from collections import defaultdict,deque
from difflib import SequenceMatcher
from math import ceil
def resolve(ref,speech,path,starts,dp):
    owner={j:i for i,j in path if j is not None}
    extra=[0];matched=[0]
    for j,w in enumerate(speech):
        i=owner[j]
        extra.append(extra[-1]+int(i is None))
        matched.append(matched[-1]+int(i is not None and ref[i]==w))
    if extra[-1]<2:return path,{}
    n=len(speech);seen=defaultdict(deque);options=[]
    for j,v in enumerate(speech):
        q=seen[v]
        while q and q[0]<j-48:q.popleft()
        for t in q:
            k=j-t
            if k<2 or j+2>n:continue
            # Strong evidence of a genuinely extra phrase prevents deleting planned rhetoric.
            end=min(n,j+k)
            if extra[end]-extra[t]<max(2,ceil(.60*k)):continue
            if len(set(speech[t:j]))<2:continue
            right=speech[j:end];left=speech[t:j]
            common=0
            for u,w in zip(left,right):
                if u!=w:break
                common+=1
            score=1. if left==right else 0.
            if not score and k>=5:
                score=SequenceMatcher(None,left,right,autojunk=False).ratio()
            if score>=.79 and end-j>=.78*k and matched[end]-matched[t]>=2:
                options.append((2+score+.02*k,t,j,end,'possible_repetition'))
            elif 3<=k<=12 and 2<=common<k and matched[j]-matched[t]<=1 and matched[j+common]-matched[j]>=2:
                options.append((1.5+.05*common,t,j,min(n,j+k),'possible_self_correction'))
        q.append(j)
    if not options:return path,{}
    occupied=set();forced={}
    for strength,a,b,end,kind in sorted(options,reverse=True):
        if occupied.intersection(range(a,end)):continue
        occupied.update(range(a,end))
        for j in range(a,b):forced[j]=(a,b,end,kind)
    indices=[j for j in range(n) if j not in forced]
    core=dp(ref,[speech[j] for j in indices],starts)
    revised=[];tip=0
    for i,q in core:
        if q is None:revised.append((i,None));continue
        j=indices[q]
        for z in range(tip,j):revised.append((None,z))
        revised.append((i,j));tip=j+1
    for z in range(tip,n):revised.append((None,z))
    support=sum(i is not None and j is not None and ref[i]==speech[j] for i,j in revised)
    if support<matched[-1]-1:return path,{}
    return revised,forced
