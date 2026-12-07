import pytest
from churn_analysis import capacity_review

def test_budget():
    r=capacity_review([0,1,1,0],[.1,.9,.8,.2],(.25,.5,1))
    assert r[0]["contacted"]==1 and r[0]["tp"]==1
    assert r[1]["recall"]==1 and r[1]["lift"]==2
    assert r[2]["lift"]==1
def test_ties():
    assert capacity_review([0,1],[.5,.5],(.5,))[0]["tp"]==0
def test_invalid():
    with pytest.raises(ValueError):capacity_review([0,0],[.1,.2])
