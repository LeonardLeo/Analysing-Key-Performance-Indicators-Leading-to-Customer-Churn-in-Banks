"""Reproducible customer churn evaluation with explicit feature availability assumptions."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             precision_score, recall_score, f1_score, confusion_matrix,
                             precision_recall_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

TARGET="Exited"
CATEGORIES=("Geography","Gender")
CORE=("CreditScore","Geography","Gender","Age","Tenure","Balance","NumOfProducts","HasCrCard","IsActiveMember","EstimatedSalary")
EXTENDED=CORE+("Satisfaction Score","Card Type","Point Earned")
SCENARIOS={"account_profile":CORE,"additional_fields":EXTENDED,"complaint_stress":EXTENDED+("Complain",)}
REQUIRED={"CustomerId",TARGET,*SCENARIOS["complaint_stress"]}


def validate(frame):
    if not REQUIRED<=set(frame):
        raise ValueError("Required fields are missing")
    if frame.CustomerId.isna().any() or frame.CustomerId.duplicated().any():
        raise ValueError("Customer IDs must be nonmissing and unique")
    for name in (TARGET,"Complain","HasCrCard","IsActiveMember"):
        if not frame[name].isin([0,1]).all():
            raise ValueError(f"{name} must contain binary values")
    if frame[TARGET].nunique()!=2:
        raise ValueError("Both outcome classes are required")
    for name in set(EXTENDED)-set(CATEGORIES)-{"Card Type"}:
        if not pd.api.types.is_numeric_dtype(frame[name]) or np.isinf(frame[name].dropna()).any():
            raise ValueError(f"{name} must contain finite numeric values or missing data")
    return frame


def partition(frame,seed=42):
    y=frame[TARGET]
    development,test=train_test_split(np.arange(len(frame)),test_size=.2,stratify=y,random_state=seed)
    train,val=train_test_split(development,test_size=.25,stratify=y.iloc[development],random_state=seed)
    groups=[set(frame.CustomerId.iloc[x]) for x in (train,val,test)]
    if any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError("Customer leakage between splits")
    return train,val,test


def build_model(name,features,seed):
    categorical=[c for c in features if c in (*CATEGORIES,"Card Type")]
    numeric=[c for c in features if c not in categorical]
    preprocess=ColumnTransformer([
        ("numeric",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),numeric),
        ("categorical",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore",sparse_output=False)),categorical)])
    models={"prior":DummyClassifier(strategy="prior"),
            "logistic":LogisticRegression(max_iter=1500,random_state=seed),
            "histogram":HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=1,random_state=seed),
            "forest":RandomForestClassifier(n_estimators=150,min_samples_leaf=10,n_jobs=2,random_state=seed)}
    return make_pipeline(preprocess,models[name])


def choose_threshold(y,p,ratio=5):
    """Choose threshold solely on validation observations, for an illustrative FN/FP loss ratio."""
    if ratio<=0 or not np.isfinite(ratio):
        raise ValueError("Cost ratio must be finite and positive")
    y=np.asarray(y);p=np.asarray(p,dtype=float)
    if y.ndim!=1 or p.ndim!=1 or not len(y) or len(y)!=len(p) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("Expected matched binary labels and finite probabilities in [0,1]")
    candidates=np.r_[0.,np.unique(p),np.nextafter(1.,2.)]
    # Sorted cumulative counts give exact costs in O(n log n).
    order=np.argsort(p,kind="stable")
    sorted_p=np.asarray(p)[order]
    positive=np.r_[0,np.cumsum(np.asarray(y)[order])]
    index=np.searchsorted(sorted_p,candidates,side="left")
    fn=positive[index]
    fp=len(p)-index-(positive[-1]-fn)
    cost=ratio*fn+fp
    return float(candidates[np.flatnonzero(cost==cost.min())[-1]])


def metrics(y,p,threshold):
    pred=np.asarray(p)>=threshold
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    return {"roc_auc":float(roc_auc_score(y,p)),"average_precision":float(average_precision_score(y,p)),
            "brier":float(brier_score_loss(y,p)),"threshold":float(threshold),
            "precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),
            "f1":float(f1_score(y,pred,zero_division=0)),
            "tn":tn,"fp":fp,"fn":fn,"tp":tp,"flagged":int(pred.sum()),
            "illustrative_cost":5*fn+fp}


def interval(events,n):
    z=1.959963984540054
    p=events/n
    d=1+z*z/n
    centre=(p+z*z/(2*n))/d
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0.,float(centre-radius)),min(1.,float(centre+radius))]


def segment_rows(frame):
    work=frame.assign(age_band=pd.cut(frame.Age,[0,30,40,50,60,np.inf],include_lowest=True))
    result=[]
    for c in ("Geography","Gender","age_band","NumOfProducts","IsActiveMember"):
        for label,g in work.groupby(c,observed=True,dropna=False):
            n=len(g);exited=int(g[TARGET].sum())
            if n>=30:
                result.append({"field":c,"group":str(label),"n":n,"exited":exited,"rate":exited/n,"wilson_95":interval(exited,n)})
    return result


def repeated_evaluation(frame,seeds=(42,71,103,137,181)):
    """Fixed account-profile models; repeated random splits are not independent cohorts."""
    validate(frame)
    records=[]
    for seed in seeds:
        train,val,test=partition(frame,seed)
        y=frame[TARGET]
        X=frame[list(CORE)]
        for name in ("prior","logistic","histogram","forest"):
            model=build_model(name,CORE,seed)
            model.fit(X.iloc[train],y.iloc[train])
            pv=model.predict_proba(X.iloc[val])[:,1]
            pt=model.predict_proba(X.iloc[test])[:,1]
            t=choose_threshold(y.iloc[val],pv)
            records.append({"seed":seed,"model":name,**metrics(y.iloc[test],pt,t)})
    summary=[]
    for name in ("prior","logistic","histogram","forest"):
        values=[r for r in records if r["model"]==name]
        item={"model":name,"splits":len(values)}
        for metric in ("average_precision","roc_auc","brier"):
            x=np.array([r[metric] for r in values])
            item[metric]={"mean":float(x.mean()),"min":float(x.min()),"max":float(x.max())}
        summary.append(item)
    return {"seeds":list(seeds),"runs":records,"summary":summary,
            "interpretation":"Overlapping random holdouts of one source; ranges describe sensitivity, not independent confidence intervals."}


def subgroup_evaluation(frame,y,p,threshold):
    """Aggregate error-rate diagnostics, suppress groups with inadequate class support."""
    result=[]
    for field in ("Geography","Gender"):
        for label in sorted(frame[field].dropna().unique()):
            mask=frame[field].to_numpy()==label
            yy=np.asarray(y)[mask];pp=np.asarray(p)[mask]
            if len(yy)<50 or min(int(yy.sum()),int((1-yy).sum()))<20:
                continue
            m=metrics(yy,pp,threshold)
            result.append({"field":field,"group":str(label),"n":len(yy),"positives":int(yy.sum()),
                           "recall":m["recall"],"false_positive_rate":m["fp"]/(m["fp"]+m["tn"]),
                           "precision":m["precision"],"brier":m["brier"],"average_precision":m["average_precision"]})
    return result


def capacity_review(y, p, fractions=(.05,.10,.20,.30,.40)):
    """Rank by score under a fixed contact budget; ties follow stable row order."""
    y=np.asarray(y)
    p=np.asarray(p,dtype=float)
    if len(y)!=len(p) or not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or not y.sum():
        raise ValueError("Expected finite scores and binary labels with positive outcomes")
    ranked=y[np.argsort(-p,kind="stable")]
    result=[]
    for fraction in fractions:
        if not 0<fraction<=1:
            raise ValueError("Capacity must be in (0,1]")
        k=max(1,int(np.floor(len(y)*fraction)))
        tp=int(ranked[:k].sum())
        expected=k*float(y.mean())
        result.append({"capacity":float(fraction),"contacted":k,"tp":tp,"fp":k-tp,
                       "fn":int(y.sum())-tp,"precision":tp/k,"recall":tp/int(y.sum()),
                       "random_expected":expected,"lift":tp/expected})
    return result


def run(frame,seed=42,models=("prior","logistic","histogram","forest")):
    validate(frame)
    train,val,test=partition(frame,seed)
    y=frame[TARGET]
    records=[];curves={};probabilities={}
    for scenario,features in SCENARIOS.items():
        for name in models:
            model=build_model(name,features,seed)
            X=frame[list(features)]
            model.fit(X.iloc[train],y.iloc[train])
            pv=model.predict_proba(X.iloc[val])[:,1]
            pt=model.predict_proba(X.iloc[test])[:,1]
            threshold=choose_threshold(y.iloc[val],pv)
            key=scenario+"/"+name
            record={"scenario":scenario,"model":name,"validation":metrics(y.iloc[val],pv,threshold),"test":metrics(y.iloc[test],pt,threshold)}
            records.append(record)
            precision,recall,_=precision_recall_curve(y.iloc[test],pt)
            curves[key]={"precision":precision.tolist(),"recall":recall.tolist()}
            probabilities[key]=(pv,pt)
    core=[r for r in records if r["scenario"]=="account_profile"]
    selected=max(core,key=lambda r:r["validation"]["average_precision"])
    key=selected["scenario"]+"/"+selected["model"]
    pv,pt=probabilities[key]
    sensitivity=[]
    for ratio in (1,2,5,10):
        threshold=choose_threshold(y.iloc[val],pv,ratio)
        m=metrics(y.iloc[test],pt,threshold)
        sensitivity.append({"false_negative_cost_ratio":ratio,**{k:m[k] for k in ("threshold","precision","recall","flagged","fp","fn")},"relative_cost_units":ratio*m["fn"]+m["fp"]})
    calibration=[]
    for i in range(10):
        mask=(pt>=i/10)&((pt<(i+1)/10) if i<9 else (pt<=1))
        if mask.any():
            calibration.append({"n":int(mask.sum()),"mean_probability":float(pt[mask].mean()),"observed_fraction":float(y.iloc[test].to_numpy()[mask].mean())})
    c=pd.crosstab(frame.Complain,y).reindex(index=[0,1],columns=[0,1],fill_value=0)
    return {"seed":seed,"rows":len(frame),"churned":int(y.sum()),"churn_rate":float(y.mean()),
            "splits":{k:{"n":len(v),"churned":int(y.iloc[v].sum())} for k,v in zip(("train","validation","test"),(train,val,test))},
            "complaint_table":{"no_complaint_retained":int(c.loc[0,0]),"no_complaint_churned":int(c.loc[0,1]),"complaint_retained":int(c.loc[1,0]),"complaint_churned":int(c.loc[1,1])},
            "complaint_agreement":float((frame.Complain==y).mean()),"features":{k:list(v) for k,v in SCENARIOS.items()},
            "models":records,"segments":segment_rows(frame),"selected_account_model":key,
            "subgroup_errors":subgroup_evaluation(frame.iloc[test],y.iloc[test],pt,selected["test"]["threshold"]),
            "capacity_review":capacity_review(y.iloc[test],pt),"test_prevalence":float(y.iloc[test].mean()),"threshold_sensitivity":sensitivity,"calibration":calibration,"pr_curves":curves,
            "limitations":["No observation or churn dates are supplied; random holdout is not prospective validation.",
            "Feature availability is unverified. Complaint agreement is a potential leakage signal, not proof of timing.",
            "Cost ratios are hypothetical and do not estimate intervention effectiveness or financial return.",
            "Segment differences are descriptive; Wilson intervals assume independent observations."]}


def plots(result,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","axes.facecolor":"white"})
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    colors={"account_profile":"#50354e","additional_fields":"#9c899b","complaint_stress":"#a05d82"}
    models=list(dict.fromkeys(r["model"] for r in result["models"]))
    for j,(scenario,color) in enumerate(colors.items()):
        vals=[next(r["test"]["average_precision"] for r in result["models"] if r["model"]==m and r["scenario"]==scenario) for m in models]
        ax.bar(np.arange(len(models))+(j-1)*.24,vals,width=.23,color=color,label=scenario.replace("_"," "))
    ax.axhline(result["test_prevalence"],color="#555555",ls="--",label="test prevalence")
    ax.set(xticks=np.arange(len(models)),xticklabels=["Prior","Logistic","Hist. boosting","Random forest"],ylim=(0,1.07),ylabel="Average precision",title="Feature availability changes apparent model performance")
    ax.legend(loc="upper left",fontsize=9,ncol=2)
    fig.savefig(output/"feature-availability.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    for r in result["models"]:
        if r["scenario"]=="account_profile" and r["model"]!="prior":
            c=result["pr_curves"][r["scenario"]+"/"+r["model"]]
            names={"logistic":"Logistic regression","histogram":"Histogram boosting","forest":"Random forest"}
            ax.step(c["recall"][::-1],c["precision"][::-1],where="pre",color={"logistic":"#9c899b","histogram":"#50354e","forest":"#a05d82"}[r["model"]],label=f'{names[r["model"]]} · AP {r["test"]["average_precision"]:.3f}')
    ax.axhline(result["test_prevalence"],ls="--",color="#555555",label=f'Prior baseline · AP {result["test_prevalence"]:.3f}')
    ax.set(xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.03),title="Account-profile models on the untouched test split")
    ax.legend();fig.savefig(output/"precision-recall.png",dpi=160);plt.close(fig)
    seg=[r for r in result["segments"] if r["field"]=="Geography"]
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    rates=np.array([r["rate"] for r in seg]);bounds=np.array([r["wilson_95"] for r in seg])
    ax.barh([r["group"] for r in seg],rates,xerr=np.vstack([rates-bounds[:,0],bounds[:,1]-rates]),color="#50354e",capsize=4)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set(xlabel="Observed churn proportion (95% Wilson intervals)",title="Churn by geography")
    fig.savefig(output/"geography.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5),layout="constrained")
    ax.plot([0,1],[0,1],ls="--",color="#777777",label="perfect calibration")
    ax.scatter([r["mean_probability"] for r in result["calibration"]],[r["observed_fraction"] for r in result["calibration"]],s=[15+np.sqrt(r["n"])*4 for r in result["calibration"]],color="#50354e",label="selected account model")
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted probability",ylabel="Observed churn fraction",title="Held-out probability calibration")
    ax.legend();fig.savefig(output/"calibration.png",dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("Customer-Churn-Records.csv"))
    p.add_argument("--output",type=Path,default=Path("results/churn"))
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    frame=pd.read_csv(args.data)
    result=run(frame,args.seed)
    result["repeated_evaluation"]=repeated_evaluation(frame)
    result["source_sha256"]=hashlib.sha256(args.data.read_bytes()).hexdigest()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"analysis.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    plots(result,args.output)
    from churn_dashboard import render
    (args.output/"dashboard.html").write_text(render(result),encoding="utf-8")
    print("CHURN_AGGREGATE "+json.dumps({k:v for k,v in result.items() if k!="pr_curves"},allow_nan=False))


if __name__=="__main__":
    main()
