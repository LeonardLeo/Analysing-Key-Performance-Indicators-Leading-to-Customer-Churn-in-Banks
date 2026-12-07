import json
import math
from pathlib import Path

def split(path):
    text=Path(path).read_text(encoding="utf-8")
    prefix,rest=text.split('<script type="application/json" id="data">',1)
    body,suffix=rest.split("</script>",1)
    return prefix,suffix,json.loads(body)

a,b,c=split("docs/dashboard.html")
x,y,z=split("results/churn/dashboard.html")
assert a==x and b==y,"Committed dashboard template differs"
def compare(left,right,path="report"):
    if isinstance(left,dict) and isinstance(right,dict):
        assert left.keys()==right.keys(),path
        for key in left:compare(left[key],right[key],path+"/"+key)
    elif isinstance(left,list) and isinstance(right,list):
        assert len(left)==len(right),path
        for i,(l,r) in enumerate(zip(left,right)):compare(l,r,f"{path}/{i}")
    elif isinstance(left,(int,float)) and isinstance(right,(int,float)) and not isinstance(left,bool) and not isinstance(right,bool):
        if isinstance(left,int) and isinstance(right,int):
            assert left==right,path
        else:
            assert math.isclose(left,right,rel_tol=1e-12,abs_tol=1e-12),path
    else:
        assert type(left) is type(right) and left==right,path
compare(c,z)
compare(json.loads(Path("docs/results.json").read_text(encoding="utf-8")),z,"aggregate")
print("Committed dashboard matches current generated report")
