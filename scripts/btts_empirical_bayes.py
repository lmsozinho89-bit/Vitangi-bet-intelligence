"""Diagnostic-only empirical-Bayes BTTS probability recalibration."""
import math
from datetime import date, datetime

EDGES=tuple(i/20 for i in range(21))
PRIOR=20.0
MIN_TRAIN=100
MIN_VAL=30
THRESHOLD=0.70


def _rows(data):
    result=[]
    for row in data:
        if not isinstance(row,(tuple,list)) or len(row)!=4: continue
        when,_,p,y=row
        day=when.date() if isinstance(when,datetime) else when if isinstance(when,date) else None
        if day is None or isinstance(p,bool) or not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<=1 or isinstance(y,bool) or y not in (0,1): continue
        result.append((day,float(p),int(y)))
    return sorted(result,key=lambda r:r[0])


def _fit(rows):
    blocks=[]
    for lo,hi in zip(EDGES[:-1],EDGES[1:]):
        sample=[(p,y) for p,y in rows if lo<=p<hi or (hi==1 and p==1)]
        n=len(sample); weight=n+PRIOR
        center=(lo+hi)/2
        estimate=(sum(y for _,y in sample)+PRIOR*center)/weight
        blocks.append({"lo":lo,"hi":hi,"weight":weight,"total":estimate*weight})
        while len(blocks)>1 and blocks[-2]["total"]/blocks[-2]["weight"]>blocks[-1]["total"]/blocks[-1]["weight"]:
            right=blocks.pop(); left=blocks.pop()
            blocks.append({"lo":left["lo"],"hi":right["hi"],"weight":left["weight"]+right["weight"],"total":left["total"]+right["total"]})
    return blocks


def _apply(model,p):
    for b in model:
        if b["lo"]<=p<b["hi"] or (b["hi"]==1 and p==1):
            return min(1-1e-8,max(1e-8,b["total"]/b["weight"]))
    return p


def _metrics(rows):
    n=len(rows)
    if not n:return {"observations":0,"brier":None,"logLoss":None,"ece":None,"equalFrequencyEce":None,"equalFrequencyMaxGap":None}
    brier=sum((p-y)**2 for p,y in rows)/n
    loss=-sum(y*math.log(max(1e-8,p))+(1-y)*math.log(max(1e-8,1-p)) for p,y in rows)/n
    ece=0.0
    for lo,hi in zip(EDGES[:-1],EDGES[1:]):
        bucket=[(p,y) for p,y in rows if lo<=p<hi or (hi==1 and p==1)]
        if bucket:ece+=len(bucket)/n*abs(sum(p for p,_ in bucket)/len(bucket)-sum(y for _,y in bucket)/len(bucket))
    ordered=sorted(rows); chunks=[ordered[i*n//10:(i+1)*n//10] for i in range(10) if ordered[i*n//10:(i+1)*n//10]]
    gaps=[abs(sum(p for p,_ in x)/len(x)-sum(y for _,y in x)/len(x)) for x in chunks]
    return {"observations":n,"brier":round(brier,6),"logLoss":round(loss,6),"ece":round(ece,6),
            "equalFrequencyEce":round(sum(len(x)/n*g for x,g in zip(chunks,gaps)),6),"equalFrequencyMaxGap":round(max(gaps),6)}


def evaluate_btts_empirical_bayes(dated_rows,threshold=THRESHOLD):
    rows=_rows(dated_rows); days=sorted({r[0] for r in rows})
    if len(days)<10:return {"status":"INSUFFICIENT_DATES","observations":len(rows),"activationAllowed":False}
    cutoff=days[int(len(days)*.8)]; train=[r for r in rows if r[0]<cutoff]; hold=[r for r in rows if r[0]>=cutoff]
    train_days=sorted({r[0] for r in train}); folds=[]
    for start,end in ((.50,.70),(.70,.85),(.85,1.0)):
        i=int(len(train_days)*start); j=int(len(train_days)*end)
        if i<1 or j<=i:continue
        fit=[(p,y) for d,p,y in train if d<train_days[i]]
        val=[(d,p,y) for d,p,y in train if train_days[i]<=d and (j==len(train_days) or d<train_days[j])]
        if len(fit)<MIN_TRAIN or len(val)<MIN_VAL:continue
        model=_fit(fit); cand=[(_apply(model,p),y) for _,p,y in val]; base=[(p,y) for _,p,y in val]
        cm,bm=_metrics(cand),_metrics(base)
        cohort=[(index, candidate_probability, outcome) for index,(candidate_probability,outcome) in enumerate(cand) if candidate_probability>=threshold]
        gain=sum((base[index][0]-outcome)**2-(candidate_probability-outcome)**2
                 for index,candidate_probability,outcome in cohort)/len(cohort) if len(cohort)>=MIN_VAL else None
        cal=cm["ece"]<=bm["ece"]+.02 and cm["equalFrequencyEce"]<=bm["equalFrequencyEce"]+.02 and cm["equalFrequencyMaxGap"]<=bm["equalFrequencyMaxGap"]+.05
        folds.append({"fitObservations":len(fit),"validationObservations":len(val),"candidate":cm,"baseline":bm,
                      "calibrationNonInferior":cal,"thresholdObservations":len(cohort),"thresholdBrierImprovement":round(gain,6) if gain is not None else None})
    score=sum(f["candidate"]["brier"]<f["baseline"]["brier"] and f["candidate"]["logLoss"]<f["baseline"]["logLoss"] for f in folds)
    tail=sum(f["thresholdObservations"]>=MIN_VAL and f["thresholdBrierImprovement"] is not None and f["thresholdBrierImprovement"]>0 for f in folds)
    passed=len(folds)==3 and score>=2 and tail>=2 and all(f["calibrationNonInferior"] for f in folds)
    report={"status":"NO_ROBUST_INNER_CANDIDATE","method":"fixed 5-point Beta-binomial reliability bands with monotone PAV pooling",
            "observations":len(rows),"trainingObservations":len(train),"outerHoldoutObservations":len(hold),
            "outerHoldoutCutoff":cutoff.isoformat(),"innerFolds":folds,"innerImprovingFolds":score,
            "innerThresholdImprovingFolds":tail,"outerHoldoutUsedForSelection":False,"activationAllowed":False}
    if not passed:return report
    model=_fit([(p,y) for _,p,y in train]); cand=[(_apply(model,p),y) for _,p,y in hold]; base=[(p,y) for _,p,y in hold]
    cm,bm=_metrics(cand),_metrics(base); inds=[i for i,(p,_) in enumerate(cand) if p>=threshold]
    gain=sum((base[i][0]-base[i][1])**2-(cand[i][0]-cand[i][1])**2 for i in inds)/len(inds) if len(inds)>=MIN_VAL else None
    ok=len(cand)==len(base) and cm["brier"]<bm["brier"] and cm["logLoss"]<bm["logLoss"] and cm["ece"]<=bm["ece"]+.02 and cm["equalFrequencyEce"]<=bm["equalFrequencyEce"]+.02 and cm["equalFrequencyMaxGap"]<=bm["equalFrequencyMaxGap"]+.05 and gain is not None and gain>0
    report.update({"status":"DIAGNOSTIC_CANDIDATE_SURVIVED_OUTER" if ok else "CANDIDATE_NOT_CONFIRMED_ON_OUTER_HOLDOUT",
                   "outerHoldout":{"candidate":cm,"baseline":bm,"thresholdObservations":len(inds),"thresholdBrierImprovement":round(gain,6) if gain is not None else None}})
    return report
