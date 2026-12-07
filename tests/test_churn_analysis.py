import numpy as np
import pandas as pd
import pytest
from churn_analysis import validate,partition,choose_threshold,metrics,run,CORE,SCENARIOS


def fixture():
    rng=np.random.default_rng(7);n=120;y=np.array([0,1]*60)
    return pd.DataFrame({"CustomerId":np.arange(n),"Exited":y,"Complain":y,
        "CreditScore":rng.integers(400,800,n),"Geography":["France","Spain","Germany"]*40,
        "Gender":["Female","Male"]*60,"Age":rng.integers(20,70,n),"Tenure":rng.integers(0,10,n),
        "Balance":rng.uniform(0,10000,n),"NumOfProducts":rng.integers(1,4,n),
        "HasCrCard":rng.integers(0,2,n),"IsActiveMember":rng.integers(0,2,n),
        "EstimatedSalary":rng.uniform(1000,50000,n),"Satisfaction Score":rng.integers(1,6,n),
        "Card Type":["SILVER","GOLD"]*60,"Point Earned":rng.integers(0,1000,n)})


def test_disjoint_complete_reproducible_partitions():
    x=fixture();a=partition(x);b=partition(x)
    assert all(np.array_equal(i,j) for i,j in zip(a,b))
    assert len(set(np.concatenate(a)))==len(x)==sum(map(len,a))


def test_duplicate_customer_and_bad_labels():
    x=fixture();x.loc[1,"CustomerId"]=0
    with pytest.raises(ValueError,match="unique"):validate(x)
    x=fixture();x.loc[1,"Exited"]=2
    with pytest.raises(ValueError,match="binary"):validate(x)


def test_threshold_matches_brute_force_and_never_flags_above_one():
    y=np.array([0,1,0,1,0]);p=np.array([.1,.2,.3,.7,.9])
    for ratio in (1,2,5,10):
        t=choose_threshold(y,p,ratio)
        def cost(c):
            pred=p>=c
            return int(((~pred)&(y==1)).sum())*ratio+int((pred&(y==0)).sum())
        assert cost(t)==min(cost(c) for c in np.r_[0.,p,np.nextafter(1.,2.)])
    assert choose_threshold(np.array([0,0]),np.array([1.,1.]))>1


def test_model_output_and_feature_boundaries():
    x=fixture();before=x.copy(deep=True)
    r=run(x,models=("prior","logistic"))
    assert len(r["models"])==6
    assert "Complain" not in CORE and "CustomerId" not in SCENARIOS["complaint_stress"]
    assert r["complaint_agreement"]==1.
    assert r["selected_account_model"].startswith("account_profile/")
    for m in r["models"]:
        assert sum(m["test"][k] for k in ("tn","fp","fn","tp"))==24
    pd.testing.assert_frame_equal(x,before)


def test_real_source_integrity():
    x=pd.read_csv("Customer-Churn-Records.csv");validate(x)
    assert len(x)==10000 and int(x.Exited.sum())==2038
    assert int((x.Complain==x.Exited).sum())==9986



@pytest.mark.parametrize("y,p", [([0,1],[.2]),([0,2],[.1,.5]),([0,1],[.1,np.nan]),([0,1],[.1,1.1]),([],[])])
def test_reject_invalid_threshold_input(y,p):
    with pytest.raises(ValueError,match="matched binary"):
        choose_threshold(y,p)


def test_unseen_category_and_train_only_imputation():
    from churn_analysis import build_model
    x=fixture();features=list(CORE);train=x.iloc[:80][features].copy()
    model=build_model("logistic",features,42)
    model.fit(train,x.Exited.iloc[:80])
    trial=x.iloc[80:][features].copy()
    trial["Geography"]="unseen"
    trial["Age"]=np.nan
    assert np.isfinite(model.predict_proba(trial)).all()
    imputer=model.steps[0][1].named_transformers_["numeric"].steps[0][1]
    numeric=[c for c in features if c not in ("Geography","Gender")]
    assert imputer.statistics_[numeric.index("Age")]==train.Age.median()
