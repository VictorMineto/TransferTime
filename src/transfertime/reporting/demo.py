from .plots import labels, unit
from ..data import save
from ..engine import key
import json, numpy as np


def payload(root, c, a):
    data = dict(
        labels={t: labels[t] for t in c["domains"]},
        profile=c["profile"],
        series={},
        rows=[],
    )
    with np.load(root / "results/predictions.npz") as z:
        for t in c["domains"]:
            dates = z[t + "dates"]
            data["series"][t] = dict(
                channel=str(z[t + "names"][0]),
                start=str(dates[0])[:16],
                end=str(dates[3] + np.timedelta64(23, "D" if t == "X" else "h"))[:16],
                unit=unit(t),
                y=z[t][0, :4].flatten().tolist(),
            )
        for r in a.itertuples():
            if len(r.source) != 1 or r.method not in ["zero", "fine", "frozen", "mmd"]:
                continue

            def curve(s, m, b):
                return z[key(r.net, m, s, r.target, b, 17)][0, :4].flatten().tolist()

            data["rows"].append(
                dict(
                    n=r.net,
                    m=r.method,
                    s=r.source,
                    t=r.target,
                    b=r.budget,
                    g=r.gain,
                    x=curve("_", "scratch", r.budget),
                    y=curve(r.source, r.method, 0 if r.method == "zero" else r.budget),
                )
            )
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def demo(root, c, a):
    save(
        root / "demo/index.html",
        (html.replace("DATAHERE", payload(root, c, a))).encode(),
    )


html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TransferTime · Forecast explorer</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;background:#f3f6f9;color:#152e47;max-width:1080px;padding:4vw 3vw;font:15px system-ui}header,.line{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:36px;margin:6px 0;letter-spacing:-1px}h2{font-size:18px;margin:4px 0}small,label{font-weight:600;color:#49647c}p{line-height:1.55;color:#476179}label{flex:1}select{display:block;width:100%;margin-top:7px;padding:9px 12px;border:1px solid #c6d3df;border-radius:6px;background:white;color:#162f48;font:inherit}
article{background:white;border:1px solid #dae3ec;border-radius:12px;padding:20px;margin-top:18px}strong{font-size:30px}svg{width:100%;margin:12px 0}span{font-weight:600;margin-right:18px}table{width:100%;text-align:center;table-layout:fixed}button{width:100%;border:0;border-radius:4px;padding:12px 0;font:inherit;color:#132b42;cursor:pointer}th{font-size:13px;padding:9px 0}button.active{outline:2px solid #142e49}footer{margin-top:20px;font-size:13px}@media(max-width:600px){article{padding:10px}th,button{font-size:10px}label{min-width:105px}h1{font-size:28px}}
</style>
<header><h1>TransferTime</h1><small id="profile"></small></header>
<p>Does a pretrained network beat a fresh start? Compare forecasts on the same test observations.</p>
<div class="line" id="controls"></div>
<article><div class="line"><div><h2 id="title"></h2><small id="desc"></small></div><div><strong id="gain"></strong><br><small>Panel gain vs scratch</small></div></div>
<svg viewBox="0 0 940 286" id="plot" role="img" aria-label="Observed and predicted values over four forecast windows"></svg>
<span>● Observed</span><span style="color:#bb510b">● Scratch</span><span style="color:#225bb4">● Transfer</span>
<p id="time"></p></article>
<article><h2>Transfer matrix</h2><p>Rows are sources. Columns are targets. Select a cell to update the chart. Blue indicates a lower MAE. Blank cells were outside the protocol.</p><table id="matrix"></table></article>
<footer>Curves show one channel, seed 17. Panel gain averages paired percentage improvements over seeds and channels across the entire test period. Zero-shot weights stay fixed across budgets. Exchange dates are index labels.</footer>
<script id="data" type="application/json">DATAHERE</script><script>
const el=id=>document.getElementById(id),d=JSON.parse(el("data").textContent),L=d.labels,K=Object.keys(L),state={n:"TCN",m:"fine",b:10,t:"T",s:"E"};
el("profile").textContent=d.profile.toUpperCase()+"  /  OFFLINE FORECAST EXPLORER";
for(const [k,name] of Object.entries({n:"Network",m:"Strategy",b:"Budget",t:"Target",s:"Source"})){
 const lab=document.createElement("label");lab.innerHTML=name+'<select id="'+k+'"></select>';el("controls").append(lab);
 el(k).onchange=e=>{state[k]=k==="b"?+e.target.value:e.target.value;render()}
}
function render(){
 let a=d.rows;
 for(const k of ["n","m","b","t","s"]){
 const v=[...new Set(a.map(r=>r[k]))];if(!v.includes(state[k]))state[k]=v[0];
 el(k).innerHTML=v.map(x=>'<option value="'+x+'">'+(L[x]||({fine:"Fine-tuning",mmd:"Fine + MMD",zero:"Zero-shot",frozen:"Frozen"}[x])||x+(k==="b"?"%":""))+'</option>').join("");el(k).value=state[k];a=a.filter(r=>r[k]===state[k])
 }
 const r=a[0],u=d.series[r.t],fmt=g=>(g>=0?"+":"")+g.toFixed(2)+"%";
 el("title").textContent=L[r.s]+" → "+L[r.t];el("desc").textContent="Channel "+u.channel+" · "+u.unit+" · seed 17";
 el("gain").textContent=fmt(r.g);el("gain").style.color=r.g>=0?"#225bb4":"#bb510b";
 el("time").textContent=u.start.replace("T"," ")+" to "+u.end.replace("T"," ")+" · four windows of 24 "+(r.t==="X"?"steps":"hours");
 const vals=[...u.y,...r.x,...r.y],lo=Math.min(...vals),hi=Math.max(...vals),X=i=>93+i*8.7,Y=y=>250-224*(y-lo)/(hi-lo||1);
 let svg="";
 for(let i=0;i<5;i++){let y=lo+(hi-lo)*i/4;svg+='<path stroke="#e0e7ef" d="M92 '+Y(y)+' H925"/><text x="84" text-anchor="end" y="'+(Y(y)+5)+'">'+(+y.toPrecision(4))+'</text>'}
 for(let i=0;i<96;i+=24)svg+='<path stroke="#b3c5d3" stroke-dasharray="3 4" d="M'+X(i)+' 18 V254"/><text x="'+X(i)+'" y="278">Step '+(i+1)+'</text>';
 for(let [v,col] of [[u.y,"#172c43"],[r.x,"#bb510b"],[r.y,"#225bb4"]])svg+='<polyline fill="none" stroke="'+col+'" stroke-width="2.3" points="'+v.map((y,i)=>X(i)+","+Y(y)).join(" ")+'"/>';
 el("plot").innerHTML=svg;
 const pool=d.rows.filter(x=>x.n===r.n&&x.m===r.m&&x.b===r.b);
 el("matrix").innerHTML="<tr><th>From / to</th>"+K.map(k=>"<th>"+L[k]+"</th>").join("")+"</tr>"+K.map(s=>"<tr><th>"+L[s]+"</th>"+K.map(t=>{
 let q=pool.find(x=>x.s===s&&x.t===t);if(!q)return "<td>·</td>";
 return '<td><button class="'+(q===r?"active":"")+'" data-st="'+s+t+'" style="background:rgba('+(q.g>=0?'67,143,232,':'241,139,61,')+Math.min(.7,.08+Math.abs(q.g)/40)+')">'+fmt(q.g)+'</button></td>'}).join("")+"</tr>").join("");
 for(const b of document.querySelectorAll("button"))b.onclick=()=>{[state.s,state.t]=b.dataset.st;render()}
}render()
</script></html>"""
