"""Build a fully offline report from one or more complete fixed-weight matches."""
from html import escape
from pathlib import Path
from statistics import median
from records import ROOT, read

NAMES={2:"双人",3:"三人",4:"四人"}
COLORS={2:"#2054ce",3:"#008578",4:"#aa5c08"}

def label(b):
    return "Raw" if not b else f"S{b}"


def section(folder,config,rows,caption=""):
    title = "对阵 " + label(config.get("rival",rows[0]["rival"]))
    budgets=sorted({r["budget"] for r in rows})
    people=sorted({r["n"] for r in rows})
    ordered=sorted(rows,key=lambda r:(r["n"],r["budget"]))
    html=f'<section><h2>{title} <small>每档 {config["groups"]} 组轮座 · {sum(r["games"] for r in rows)} 局</small></h2>'
    if caption:
        html+=f'<p class="note">{escape(caption)}</p>'
    if len(budgets)>1:
        svg=[]
        def y(v):return 253-218*v
        def x(b):return 70+700*budgets.index(b)/(len(budgets)-1)
        for pct in [0,25,50,75,100]:
            h=y(pct/100)
            svg.append(f'<path d="M56 {h}H800" stroke="#e2e8f0"/><text x="3" y="{h+5}">{pct}%</text>')
        for b in budgets:
            svg.append(f'<text x="{x(b)}" y="280" text-anchor="middle">{label(b)}</text>')
        for n in people:
            data=[(x(r["budget"]),y(r["share"]),r["share"]) for r in ordered if r["n"]==n]
            coords=" ".join(f"{a},{b}" for a,b,_ in data)
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{COLORS[n]}" stroke-width="3"/>')
            for a,b,v in data:
                svg.append(f'<circle cx="{a}" cy="{b}" r="5" fill="{COLORS[n]}"><title>{NAMES[n]} {v:.1%}</title></circle>')
        html+='<div class="legend">'+' '.join(f'<b style="color:{COLORS[n]}">● {NAMES[n]}</b>' for n in people)+'</div>'
        html+='<svg viewBox="0 0 830 295" role="img" aria-label="各档搜索预算与冠军份额">'+''.join(svg)+'</svg>'
    html+='<div><table><tr><th>人数</th><th>每步模拟</th><th>局数</th><th>冠军份额</th><th>95% 区间</th><th>改选率</th><th>平均深度</th><th>模拟 / 秒</th></tr>'
    for r in ordered:
        n=r["n"]
        m=r["candidate"]
        ci=r["interval"]
        text=f'{ci[0]:.1%} – {ci[1]:.1%}' if ci and ci[0]!=ci[1] else "—"
        html+=f'''<tr><td style="color:{COLORS[n]}">{NAMES[n]}</td><td>{label(r["budget"])}</td>
        <td>{r["games"]}</td><td><strong>{r["share"]:.1%}</strong></td><td>{text}</td>
        <td>{m["changed"]/m["moves"]:.1%}</td><td>{m["mean_depth"]:.2f}</td><td>{m["simulations_s"]:,}</td></tr>'''
    return html+f'</table></div><p>起始种子 {config["seed"]} · 每树并行 {config["width"]} · {folder.name}</p></section>'


def render(folders, output, latency=None, captions=None):
    panels=[]
    hashes=set()
    for folder in folders:
        config=read(folder/"config.json")
        if not read(folder/"complete.json").get("ok"):
            raise ValueError("unfinished run")
        hashes.add(config["sha256"])
        rows=[read(f) for f in folder.glob("*p-S*.json")]
        panels.append(section(folder,config,rows,(captions or {}).get(folder.name,"")))
    extra=""
    if latency:
        data=read(latency)
        hashes.add(data["sha256"])
        rows=data["samples"]
        extra='<section><h2>单桌思考耗时 <small>独立计时 · 预热后 · 每步中位数</small></h2><div class="times">'
        for b in sorted({s["budget"] for s in rows}):
            times=[s["ms"] for s in rows if s["budget"]==b]
            extra+=f'<span>{label(b)}<br><strong>{median(times):.2f}</strong> ms</span>'
        extra+='</div><p>三个模式分别抽取不同对局阶段的局面。单桌从空树开始，批量比赛中的吞吐率不可直接换算为单桌延迟。</p></section>'
    if len(hashes)!=1:
        raise ValueError("different weights")
    header="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AzulZero · 搜索对照报告</title><style>
body{max-width:960px;margin:35px auto;padding:0 3%;background:#f2f5fb;font:15px/1.65 'Segoe UI','Microsoft YaHei',sans-serif;color:#122644;font-variant-numeric:tabular-nums}
section{padding:22px 3%;margin:18px 0;background:white;border:1px solid #dce4f0;border-radius:16px;break-inside:avoid}
.note{font-size:15px;border-left:3px solid #3065dc;padding:9px 14px;background:#f1f6ff;color:#203f73}
h1,h2{margin:3px 0 9px}h2{font-size:20px}p,small,svg{color:#546584;fill:#546584;font-size:13px;font-weight:400}small{margin-left:12px}
svg{max-width:100%;width:840px;display:block;margin:auto}.legend{text-align:center;word-spacing:8px}.times{display:flex;justify-content:space-between;gap:15px;flex-wrap:wrap}.times strong{font-size:23px}div{overflow-x:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}td,th{padding:9px 8px;border-bottom:1px solid #ebeff6}th{background:#f4f7fc;color:#425274}td:first-child,th:first-child{text-align:left}b{color:#2159d9}
</style><body><b>AZULZERO　/　V1.5</b><h1>搜索预算与冠军份额</h1>"""
    notes="""每桌一个待测座位，其余座位均为标题所示的对手。Raw 直接选择网络首选，S 后数字为每步新增的模拟次数。全部使用相同权重，轮流换座，并列第一均分。均势参考为双人 50%、三人 33.3%、四人 25%。<p>按发砖种子整组重采样 4,000 次，估算 95% 区间。组数不足 8 或区间退化时显示 —。改选率为搜索结果与该局面网络首选不同的比例。深度按实际模拟动作数统计。对照数据仅代表这些电脑对手。</p>"""
    output.write_text(header+notes+extra+''.join(panels)+
        f'<p>{escape(config["hardware"])} · 权重 SHA-256 {config["sha256"][:16]}…</p></body></html>',encoding="utf-8")
    print(output)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--latency",type=Path)
    p.add_argument("--output",type=Path,default=ROOT/"search_report.html")
    a=p.parse_args()
    render(a.folders,a.output,a.latency)
