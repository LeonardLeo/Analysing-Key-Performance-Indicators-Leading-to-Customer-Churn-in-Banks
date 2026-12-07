from pathlib import Path
import json,base64
from playwright.sync_api import sync_playwright

def main():
    out=Path("results/churn");path=out/"dashboard.html"
    with sync_playwright() as p:
        browser=p.chromium.launch()
        for width,height in [(1440,1000),(390,844),(320,740)]:
            page=browser.new_page(viewport={"width":width,"height":height})
            errors=[];external=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("request",lambda r:external.append(r.url) if r.url.startswith(("http:","https:")) else None)
            page.goto(path.resolve().as_uri())
            assert not errors,errors
            for name in ("Overview","Segments","Models","Decisions","Reliability","Method"):
                page.get_by_role("button",name=name,exact=True).click()
                if name=="Segments":
                    page.get_by_label("Segment field").select_option("Gender")
                    assert page.get_by_text("Female",exact=True).count()>0
                if name=="Models":
                    page.get_by_label("Feature scenario").select_option("complaint_stress")
                    assert page.get_by_text("Repeated holdout sensitivity",exact=True).is_visible()
                    assert page.get_by_text("Potential outcome leakage:",exact=False).is_visible()
                    if width<=720:
                        for title in ("View model metrics","View repeated holdout results"):
                            summary=page.get_by_text(title,exact=True)
                            assert not summary.locator("..").get_attribute("open")
                            summary.click()
                            assert summary.locator("..").locator("tbody tr").first.is_visible()
                            summary.click()
                if name=="Decisions":
                    page.get_by_label("Relative cost").select_option("10")
                    assert page.get_by_text("1,050",exact=True).is_visible()
                    page.get_by_label("Contact budget").select_option("0.1")
                    assert page.get_by_text("200",exact=True).count()>0
                    assert page.get_by_text("167",exact=True).count()>0
                if name=="Reliability":
                    assert page.get_by_role("img",name="Calibration scatterplot",exact=False).is_visible()
                    assert page.get_by_text("False-positive rates by geography",exact=True).is_visible()
                    page.get_by_label("Subgroup field").select_option("Gender")
                    assert page.get_by_text("False-positive rates by gender",exact=True).is_visible()
                    page.get_by_text("View subgroup statistics",exact=True).click()
                    if width<=720:
                        assert page.locator("td[data-label='False-positive rate']").first.is_visible()
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
                assert page.locator(".label strong").evaluate_all("(els) => els.every(e => e.getBoundingClientRect().height <= 24)")
                page.screenshot(path=str(out/f"{name.lower()}-{width}.png"),full_page=True)
                if width!=320:
                    shot=page.screenshot(type="jpeg",quality=82,full_page=True)
                    data=base64.b64encode(shot).decode()
                    for i in range(0,len(data),6000):print(f"CHURN_SHOT_{name.lower()}_{width}_{i//6000} "+data[i:i+6000],flush=True)
                page.evaluate(Path("/tmp/churn-axe/node_modules/axe-core/axe.min.js").read_text(encoding="utf-8"))
                result=page.evaluate("async()=>await axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa']}})")
                assert not result["violations"],[(v["id"],v["impact"]) for v in result["violations"]]
            assert not errors and not external,(errors,external)
            page.close()
        browser.close()
    from PIL import Image
    from io import BytesIO
    for name in ("feature-availability","precision-recall","geography","calibration"):
        with Image.open(out/f"{name}.png") as im:
            im.thumbnail((1400,1000)); buf=BytesIO();im.convert("RGB").save(buf,format="JPEG",quality=88)
            data=base64.b64encode(buf.getvalue()).decode()
            for i in range(0,len(data),6000):print(f"CHURN_SHOT_figure_{name}_{i//6000} "+data[i:i+6000],flush=True)
    for name,path in [("dashboard",out/"dashboard.html"),("aggregate",out/"analysis.json"),("holdout",Path("docs/figures/repeated-holdout.svg"))]:
        raw=path.read_bytes() if name!="aggregate" else json.dumps({k:v for k,v in json.loads(path.read_text()).items() if k!="pr_curves"},indent=2,allow_nan=False).encode()
        data=base64.b64encode(raw).decode()
        for i in range(0,len(data),6000):print(f"CHURN_DOC_{name}_{i//6000} "+data[i:i+6000],flush=True)
    print("All 18 browser view checks passed")
if __name__=="__main__":main()
