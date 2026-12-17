"""Local console for one supervised training worker. Standard library only."""
from datetime import datetime
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from records import ROOT, RUNS, ID, VERSION, history, read

V21 = __name__=="__main__" and "--v21" in sys.argv
V2 = V21 or (__name__=="__main__" and "--v2" in sys.argv)
stop_at=None
if V21 and "--stop-at" in sys.argv:
    stop_at=datetime.fromisoformat(sys.argv[sys.argv.index("--stop-at")+1])
if V2:
    RUNS=ROOT/("az21_runs" if V21 else "az_runs")
if V21 and not stop_at and (RUNS/"stop-at.txt").exists():
    stop_at=datetime.fromisoformat((RUNS/"stop-at.txt").read_text(encoding="utf8").strip())
HOST = "127.0.0.1"
PORT = 8767 if V21 else 8766 if V2 else 8765
URL = f"http://{HOST}:{PORT}"
LOCK = threading.Lock()
gpu = None
worker = None
selected = None
pending = False
SEEDS = 16
last_view = time.monotonic()


def monitor():
    global gpu
    while True:
        try:
            line = subprocess.check_output(["nvidia-smi", "--id=0",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits"], timeout=4,
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0), text=True).strip()
            name,util,used,capacity,temp = line.split(", ")
            gpu = dict(name=name,util=int(util),used=int(used),capacity=int(capacity),temp=int(temp))
        except (ValueError, OSError, subprocess.SubprocessError):
            gpu = None
        time.sleep(2)


def events(folder):
    try:
        with (folder/"log.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.endswith("\n"):
                    yield json.loads(line)
    except (OSError,ValueError):
        return


def latest():
    if selected:
        return selected
    for folder in sorted(RUNS.glob("*"),reverse=True):
        if ID.fullmatch(folder.name):
            head = next(events(folder),{})
            if V2 and head.get("phase")=="start" and head.get("version","").startswith("az2.1-" if V21 else "az2.0-"):
                return folder
            if head.get("suite")==VERSION and head["eval_seeds"]==SEEDS and head["modes"]==[2,3,4]:
                return folder


def lineage(run):
    chain=[]
    while run and ID.fullmatch(run) and run not in chain:
        chain.append(run)
        parent=next(events(RUNS/run),{}).get("resume")
        run=Path(parent).parent.name if parent else None
    return chain


def az_probes(runs,origin):
    """Only display separate tests of this lineage against its starting network."""
    rows=[]
    if not runs or not origin:
        return rows
    for path in sorted((RUNS.parent/"az_probes").glob("*/summary.json"),reverse=True):
        data=read(path)
        models=data.get("models",[])
        if not models or (ROOT/Path(models[0]["path"]))!=(ROOT/Path(origin)):
            continue
        for model in models[1:]:
            file=ROOT/Path(model["path"])
            if file.parent.parent!=RUNS or file.parent.name not in runs:
                continue
            summary=model["comparison"]
            rows.append(dict(probe=path.parent.name,run=file.parent.name,file=file.name,
                             seed=data["config"]["seed"],budget=data["config"]["eval_sims"],
                             share=summary["shares"],gain=summary["gain"],
                             interval=summary["interval"],games=summary["games"]))
        if len(rows)>=10:
            break
    return rows[:10]


def az_state(folder):
    head={}
    last={}
    steps=[]
    runs=lineage(folder.name) if folder else []
    if folder:
        head=next(events(folder),{})
        for name in reversed(runs):
            for event in events(RUNS/name):
                if name==folder.name:
                    last=event
                if event["phase"]=="iteration":
                    steps.append(event)
    code=worker.poll() if worker else None
    active=worker is not None and code is None
    phase=last.get("phase","idle")
    if active:
        if pending:
            phase="pausing"
        elif phase=="idle":
            phase="start"
    elif code or phase not in ("idle","complete","paused"):
        phase="stopped"
    error=""
    if code and folder and (RUNS/(folder.name+".txt")).exists():
        error=(RUNS/(folder.name+".txt")).read_text(encoding="utf8",errors="replace")[-500:]
    return dict(active=active,status=phase,run=folder.name if folder else None,v21=V21,
                mean_seconds=(sum(r["elapsed"] for r in steps[-20:])/min(20,len(steps))
                              if V21 and steps else None),
                can_resume=bool(folder and (folder/"last.pt").exists()),config=head,
                step=steps[-1] if steps else {},detail=last,gpu=gpu,error=error,
                probes=az_probes(runs,head.get("origin")),
                history=[dict(i=e["iteration"],before=e["before"]["overall"],after=e["after"]["overall"],
                              match=e["match"],best=e["best_at"]) for e in steps[-200:]])


def state():
    folder = latest()
    if V2:
        return az_state(folder)
    steps, last, head = [], {}, {}
    if folder:
        for e in events(folder):
            if "folder" in e:
                head = e
            if "phase" in e:
                last = e
            if "iteration" in e:
                steps.append(e)
    last_step = steps[-1] if steps else {}
    code = worker.poll() if worker else None
    active = worker is not None and code is None
    phase = last.get("phase","idle")
    if active:
        if pending:
            phase="pausing"
        elif not last:
            phase="starting"
    elif code or phase not in ("idle","paused","complete"):
        phase="stopped"
    error = ""
    if code and folder and (RUNS/(folder.name+".txt")).exists():
        error = (RUNS/(folder.name+".txt")).read_text(encoding="utf-8", errors="replace")[-480:]
    rows = history(SEEDS)
    most = rows[-1]["run"] if rows else None
    return dict(active=active, status=phase, run=folder.name if folder else None,
                lineage=lineage(most),
                can_resume=bool(folder and (folder/"last.pt").exists()), detail=last, error=error,
                step=last_step, trace=[round(head["games_per_mode"]*len(head["modes"])/v["seconds"],1)
                                       for v in steps[-36:] if v["seconds"]>0],
                config=head, gpu=gpu, seeds=SEEDS, latest_ranked=most, rows=rows)


def command(action, iterations):
    global worker,selected,pending
    s=state()
    if action=="pause":
        if not s["active"] or not selected:
            raise ValueError("没有正在运行的任务")
        pending=True
        if selected.is_dir():
            (selected/"pause.request").touch()
        else:
            threading.Thread(target=deferred_pause,args=(selected,worker),daemon=True).start()
        return
    if s["active"]:
        raise ValueError("训练任务尚未结束")
    if action not in ("new","extend","resume") or type(iterations)!=int or not 1<=iterations<=5000:
        raise ValueError("迭代数须为 1 至 5000 的整数")
    start = []
    every = 10
    if action!="new":
        if not s["can_resume"]:
            raise ValueError("没有可用断点")
        if action=="resume":
            iterations = s["config"]["target"]-s["step"].get("iteration",s["config"].get("start",0))
            if not V2:
                every = s["config"]["eval_every"]
            if iterations<=0:
                raise ValueError("原计划已完成，请追加训练")
        start = ["--resume",str(RUNS/s["run"]/"last.pt")]
    else:
        start = ([] if V21 else ["--seed",str(time.time_ns()%400000000)] if V2 else
                 ["--games","32","--seed",str(time.time_ns()%999999999)])
    if V21 and stop_at and stop_at.date()==datetime.now().date():
        if stop_at.timestamp()<=time.time():
            raise ValueError("已到本次断电前的暂停时间。明天可继续原计划。")
        start+=["--stop-at",stop_at.isoformat()]
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    log = RUNS/(name+".txt")
    RUNS.mkdir(exist_ok=True)
    with log.open("xb") as out:
        script = "train_v21.py" if V21 else "train_v2.py" if V2 else "train.py"
        flags = [] if V2 else ["--eval-seeds",str(SEEDS),"--eval-every",str(every)]
        worker = subprocess.Popen([sys.executable,"-u",script,"--run-id",name,
                                 "--iterations",str(iterations),*flags,*start],cwd=ROOT,stdout=out,
                                 stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONUTF8="1"),
                                 creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    selected=RUNS/name
    pending=False


def deferred_pause(folder, proc):
    while proc.poll() is None:
        if folder.is_dir():
            (folder/"pause.request").touch()
            return
        time.sleep(.15)


class Console(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send(self,data,status=200,html=False):
        body = data if html else json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",("text/html" if html else "application/json")+"; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        global last_view
        if self.headers.get("Host") != f"{HOST}:{PORT}":
            return self.send({},403)
        if self.path=="/":
            return self.send((ROOT/("v2.html" if V2 else "dashboard.html")).read_bytes(),html=True)
        if self.path=="/api/state":
            last_view=time.monotonic()
            with LOCK:
                result=state()
            return self.send(result)
        self.send({},404)

    def do_POST(self):
        if (self.path!="/api/task" or self.headers.get("Origin")!=URL or
            self.headers.get("Host")!=f"{HOST}:{PORT}" or
            self.headers.get_content_type()!="application/json"):
            return self.send({},403)
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=512:
                raise ValueError("无效请求")
            data=json.loads(self.rfile.read(size))
            with LOCK:
                command(data["action"],data.get("iterations",10))
            self.send({"ok":True})
        except (ValueError,TypeError,KeyError,AttributeError,OSError) as exc:
            self.send({"message":str(exc)},400)


if __name__=="__main__":
    os.chdir(ROOT)
    try:
        server=ThreadingHTTPServer((HOST,PORT),Console)
    except OSError:
        if "--open" in sys.argv:
            webbrowser.open(URL)
        raise SystemExit(f"Port {PORT} is busy. Check the running dashboard.")
    print(URL,flush=True)
    threading.Thread(target=monitor,daemon=True).start()
    if "--open" in sys.argv:
        webbrowser.open(URL)
    server.timeout=2
    while (time.monotonic()-last_view < 900 or
           (worker is not None and worker.poll() is None)):
        server.handle_request()
    server.server_close()
