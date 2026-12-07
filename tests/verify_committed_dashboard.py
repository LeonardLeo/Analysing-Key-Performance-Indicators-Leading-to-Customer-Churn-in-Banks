import json
from pathlib import Path

def split(path):
    text=Path(path).read_text(encoding="utf-8")
    prefix,rest=text.split('<script type="application/json" id="data">',1)
    body,suffix=rest.split("</script>",1)
    return prefix,suffix,json.loads(body)

a,b,c=split("docs/dashboard.html")
x,y,z=split("results/churn/dashboard.html")
assert a==x and b==y,"Committed dashboard template differs"
assert c==z,"Committed dashboard measurements differ"
print("Committed dashboard matches current generated report")
