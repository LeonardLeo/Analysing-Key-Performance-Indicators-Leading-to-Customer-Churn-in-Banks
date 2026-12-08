"""Generate the repeated-holdout reference chart from aggregate results."""
import json
from pathlib import Path
from html import escape

def make_svg(records):
    names={"prior":"Prior baseline","logistic":"Logistic regression","histogram":"Histogram gradient boosting","forest":"Random forest"}
    rows=[]
    for i,r in enumerate(records):
        x=r["average_precision"];y=112+i*55
        start=260+460*x["min"];end=260+460*x["max"];mean=260+460*x["mean"]
        rows.append(f'<text x="24" y="{y+5}" font-size="14">{escape(names[r["model"]])}</text><line x1="{start:.2f}" x2="{end:.2f}" y1="{y}" y2="{y}" stroke="#50354e" stroke-width="5" stroke-linecap="round"/><circle cx="{mean:.2f}" cy="{y}" r="6" fill="#936a8a"/><text x="748" y="{y+5}" font-size="14">{x["mean"]:.3f}</text>')
    ticks=[]
    for i in range(6):
        x=260+460*i/5
        ticks.append(f'<line x1="{x:g}" x2="{x:g}" y1="85" y2="300" stroke="#eae4eb"/><text x="{x:g}" y="323" text-anchor="middle" font-size="12">{i/5:.1f}</text>')
    return '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="365" viewBox="0 0 820 365" role="img" aria-labelledby="title desc"><title id="title">Account-profile model performance across five random holdouts</title><desc id="desc">Average precision mean as point and observed minimum to maximum as line.</desc><rect width="820" height="365" fill="white"/><g fill="#302a35" font-family="Arial, sans-serif"><text x="24" y="33" font-size="23" font-family="Georgia, serif">Performance across five random holdouts</text><text x="24" y="57" font-size="13" fill="#625967">Account-profile features only · observed range and mean average precision</text>'+''.join(ticks)+''.join(rows)+'<text x="748" y="81" font-size="12" font-weight="700">Mean</text><text x="490" y="350" text-anchor="middle" font-size="13">Average precision</text></g></svg>'

if __name__=="__main__":
    result=json.loads(Path("results/churn/analysis.json").read_text(encoding="utf-8"))
    Path("results/churn").mkdir(parents=True,exist_ok=True)
    Path("results/churn/repeated-holdout.svg").write_text(make_svg(result["repeated_evaluation"]["summary"]),encoding="utf-8")
