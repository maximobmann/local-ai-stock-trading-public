"""Local supervisor. Invoke with .venv/Scripts/python.exe overnight.py check|start|status|stop|resume."""
import argparse
import contextlib
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

from night_data import ROOT, RUNS, REVIEWS, digest, read, atomic, guidance, verify_inputs

BASE = RUNS / "overnight"
CPU = ROOT / ".venv/Scripts/python.exe"
READER = Path.home() / "reader-gpu/Scripts/python.exe"
SOURCES = ("overnight", "night_data", "night_models", "night_reader", "night_report",
           "price_study", "price_risk", "price_turnover", "train", "guidance_cues", "guidance_data",
           "train_guidance", "train_filings", "continue_filings", "collect_filings")


def stamp():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def signature():
    return {f: digest(ROOT/(f+".py")) for f in SOURCES}


@contextlib.contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another overnight session is still active") from exc
        yield  # Closing the handle releases the lock on exit or crash.


def record(folder, job, phase, **details):
    row = dict(time=stamp(), run=folder.name, trial=job, status=phase, **details)
    for path in (RUNS/"register.jsonl", folder/"events.jsonl"):
        with path.open("a",encoding="utf8") as file:
            print(json.dumps(row, allow_nan=False),file=file)
    print(row["time"], job, phase, details.get("message",""), flush=True)


def budget(hours):
    if not math.isfinite(hours) or not 0 < hours <= 8:
        raise ValueError("Choose a duration above zero and no longer than eight hours per invocation")
    return hours * 3600


def queue(quick):
    price = ["ridge","slow"] if quick else ["ridge","slow","shrunk","fast","tree"]
    return ["guide"] + ["price-"+k for k in price] + ["price-check"] + [
        f"reader-{seed}" for seed in ([1] if quick else [1,2,3])]


def validate():
    inputs = verify_inputs()
    reviews = read(REVIEWS) if REVIEWS.exists() else []
    parts, count = guidance(reviews)
    if not CPU.is_file():
        raise RuntimeError("Missing CPU Python environment")
    print("Confirmed labels:",count,"| SEC split:",{k:len(v) for k,v in parts.items()})
    print("Reader interpreter:",str(READER) if READER.exists() else "missing, neural trials unavailable")
    print("Free space (GiB):",round(shutil.disk_usage(ROOT).free/2**30,1))
    return inputs, reviews


def resolve(name):
    if not re.fullmatch(r"night-\d{8}-\d{6}-[0-9a-f]{6}",name):
        raise ValueError("Invalid session ID")
    path=BASE/name
    if path.resolve().parent != BASE.resolve() or not (path/"plan.json").is_file():
        raise ValueError("Unknown session")
    return path


def latest(name=None):
    return resolve(name or read(BASE/"latest.json")["session"])


def verify_checkpoint(folder, item):
    dest = folder/item["attempt"]
    if dest.resolve().parent != folder.resolve():
        raise ValueError("Invalid checkpoint path")
    for key, expected in item["hashes"].items():
        p=dest/key
        if not p.is_file() or digest(p)!=expected:
            raise ValueError(f"Checkpoint changed: {key}")
    return read(dest/"result.json")


def watchdog(folder, deadline, parent):
    # Windows venv launchers can outlive their parent. The actual interpreter also enforces the stop.
    while True:
        if time.time()>=deadline or (folder/"STOP").exists() or os.getppid()!=parent:
            os._exit(75)
        time.sleep(.5)


def worker():
    name, job, attempt, device = sys.argv[2:6]
    folder=resolve(name)
    plan=read(folder/"plan.json")
    if job not in plan["queue"] or not re.fullmatch(re.escape(job)+r"-[0-9a-f]{8}",attempt):
        raise ValueError("Invalid job")
    dest=folder/attempt
    state=read(folder/"state.json")
    if state.get("active")!=attempt:
        raise ValueError("Stale worker")
    threading.Thread(target=watchdog, args=(folder,state["deadline"],os.getppid()),daemon=True).start()
    with exclusive(BASE/"worker.lock"):
        if signature()!=plan["code"] or verify_inputs()!=plan["data"]:
            raise ValueError("Source or data changed")
        if digest(folder/"reviews.json")!=plan["reviews"]:
            raise ValueError("Frozen reviews changed")
        reviews=read(folder/"reviews.json")
        if job.startswith("reader-"):
            from night_reader import reader_job
            result=reader_job(dest,reviews,int(job[-1]),device,plan["epochs"],plan["patience"])
        elif job=="guide":
            from night_models import guidance_job
            result=guidance_job(dest,reviews)
        else:
            from night_models import price_job
            later=job=="price-check"
            result=price_job(state["selected"] if later else job[6:],dest,later)
        atomic(dest/"result.json",result)


def write_state(folder, state):
    from night_report import render
    state["updated"]=stamp()
    atomic(folder/"state.json",state)
    atomic(folder/"morning.md",render(folder,state))


def fresh(quick, cpu_only):
    inputs,reviews=validate()
    name=dt.datetime.now().strftime("night-%Y%m%d-%H%M%S-")+uuid.uuid4().hex[:6]
    folder=BASE/name
    folder.mkdir()
    atomic(folder/"reviews.json",reviews)
    plan=dict(created=stamp(),data=inputs,reviews=digest(folder/"reviews.json"),code=signature(),
              quick=quick,device="cpu" if cpu_only else "auto",queue=queue(quick),
              epochs=1 if quick else 8,patience=2,minute_limit=480,
              guardrails="No 2025+ prices, 2023+ filings, broker, downloads or promotion",
              price_rule="2015-20 only. Beat ridge rank overall and 4/6 years, beat ridge and equal net, drawdown below 30%.",
              reader_rule="Best 2021 macro F1, minimum improvement .002. Stop after two misses. No selection on 2022.")
    atomic(folder/"plan.json",plan)
    state=dict(status="ready",done={},errors={},active=None,selected=None,notes=[],attempts=0)
    write_state(folder,state)
    atomic(BASE/"latest.json",{"session":name})
    record(folder,"session","created",plan=plan)
    return folder


def reason(folder, state):
    if (folder/"STOP").exists():
        return "stopped"
    if time.time()>=state["deadline"]:
        return "time limit"
    return None


def launch(folder, state, job, device):
    attempt=job+"-"+uuid.uuid4().hex[:8]
    dest=folder/attempt
    dest.mkdir()
    state.update(active=attempt,attempts=state["attempts"]+1)
    write_state(folder,state)
    record(folder,job,"started",attempt=attempt,device=device)
    exe=READER if job.startswith("reader-") else CPU
    command=[str(exe),"-u",str(Path(__file__).resolve()),"_worker",folder.name,job,attempt,device]
    env=dict(os.environ,OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="3",
             TORCH_BLAS_PREFER_HIPBLASLT="0",HF_HUB_OFFLINE="1",PYTHONUTF8="1")
    flags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
    if os.name=="nt":
        flags |= subprocess.CREATE_NEW_PROCESS_GROUP
    with (dest/"worker.log").open("w",encoding="utf8") as out:
        child=subprocess.Popen(command,env=env,stdout=out,stderr=subprocess.STDOUT,cwd=ROOT,creationflags=flags)
        try:
            while child.poll() is None:
                if reason(folder,state):
                    try:
                        child.wait(4)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    break
                time.sleep(.4)
        except BaseException:
            (folder/"STOP").touch()
            try:
                child.wait(4)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
    if child.returncode:
        if reason(folder,state):
            return False
        log=(dest/"worker.log").read_text(encoding="utf8",errors="replace").strip()
        raise RuntimeError((log.splitlines()[-1] if log else f"Worker exit {child.returncode}")[:280])
    result=read(dest/"result.json")
    if not result.get("verified"):
        raise ValueError("No verified checkpoint")
    files={str(p.relative_to(dest)):digest(p) for p in dest.rglob("*") if p.is_file() and p.name!="worker.log"}
    state["done"][job]=dict(attempt=attempt,hashes=files,device=device)
    state["errors"].pop(job,None)
    state["active"]=None
    record(folder,job,"verified",attempt=attempt,device=device,files=len(files))
    write_state(folder,state)
    return True


def run(folder,hours,cpu_only):
    from night_models import choose_price
    from night_reader import gpu_conflict
    plan=read(folder/"plan.json")
    state=read(folder/"state.json")
    if state["status"]=="complete":
        print("Already complete. See",folder/"morning.md")
        return 0
    if plan["code"]!=signature() or plan["data"]!=verify_inputs() or plan["reviews"]!=digest(folder/"reviews.json"):
        raise ValueError("Frozen inputs or code changed. Start a new session instead.")
    for item in state["done"].values():
        verify_checkpoint(folder,item)
    if state.get("active"):
        record(folder,state["active"],"interrupted",message="Restarting incomplete trial")
    (folder/"STOP").unlink(missing_ok=True)
    state.update(status="running",deadline=time.time()+budget(hours),active=None)
    write_state(folder,state)
    record(folder,"session","running",hours=hours)
    print("Report:",folder/"morning.md",flush=True)
    use_cpu=cpu_only or plan["device"]=="cpu"
    try:
        for job in plan["queue"]:
            if job in state["done"]:
                continue
            if reason(folder,state):
                break
            if shutil.disk_usage(folder).free<3*2**30:
                state["status"]="low disk space"
                break
            if job=="price-check":
                required=[k for k in plan["queue"] if k.startswith("price-") and k!=job]
                if not set(required).issubset(state["done"]):
                    state["errors"][job]="Missing development trial"
                    record(folder,job,"blocked",message=state["errors"][job])
                    continue
                state["selected"]=choose_price([verify_checkpoint(folder,state["done"][k]) for k in required])
                record(folder,job,"locked",model=state["selected"])
            devices=["cpu"]
            if job.startswith("reader-") and not use_cpu:
                conflict=gpu_conflict()
                if conflict:
                    if conflict not in state["notes"]:
                        state["notes"].append(conflict)
                        record(folder,job,"cpu fallback",message=conflict)
                else:
                    devices=["cuda","cpu"]
            for device in devices:
                if reason(folder,state):
                    break
                try:
                    if not launch(folder,state,job,device):
                        record(folder,job,"interrupted",attempt=state["active"],message=reason(folder,state))
                    break
                except Exception as e:
                    error=str(e)[:300]
                    state["errors"][job]=error
                    record(folder,job,"failed",attempt=state["active"],message=error,device=device)
                    if device=="cuda":
                        use_cpu=True
                        state["notes"].append("GPU attempt failed, retrying on CPU. "+error)
                finally:
                    state["active"]=None
                    write_state(folder,state)
        if state["status"]=="running":
            state["status"]=("complete" if len(state["done"])==len(plan["queue"])
                             else reason(folder,state) or "partial")
    except KeyboardInterrupt:
        state["status"]="stopped"
    except Exception as e:
        state["status"]="failed"
        state["notes"].append(str(e))
        raise
    finally:
        state["active"]=None
        write_state(folder,state)
        record(folder,"session",state["status"],completed=len(state["done"]))
    return 0 if state["status"]=="complete" else 2


@contextlib.contextmanager
def awake():
    # A temporary system request. The display can turn off and manual sleep still works.
    import ctypes
    requested=False
    if os.name=="nt":
        request=ctypes.windll.kernel32.SetThreadExecutionState
        request.argtypes=[ctypes.c_uint]
        request.restype=ctypes.c_uint
        requested=bool(request(0x80000001))
        if not requested:
            print("No Windows sleep prevention available. Sleep can interrupt the run.")
    try:
        yield
    finally:
        if requested:
            request(0x80000000)


def main():
    if sys.argv[1:2]==["_worker"]:
        return worker()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","start","resume","status","stop","report"])
    parser.add_argument("--hours",type=float,default=8)
    parser.add_argument("--quick",action="store_true",help="Two price candidates, one neural epoch, one seed")
    parser.add_argument("--cpu",action="store_true",help="Leave GPU free")
    parser.add_argument("--session",help="Specific session for status, stop or resume")
    args=parser.parse_args()
    if args.quick and args.action!="start":
        parser.error("--quick applies only to start. Resume keeps the saved queue.")
    if args.session and args.action in ("start","check"):
        parser.error("Use --session only with an existing session.")
    if args.action=="check":
        from night_reader import gpu_conflict
        validate()
        print("GPU preflight:",gpu_conflict() or "clear, hardware checked by reader")
        return 0
    if args.action in ("status","stop","report"):
        folder=latest(args.session)
        state=read(folder/"state.json")
        if args.action=="report":
            print((folder/"morning.md").read_text(encoding="utf8"))
            return 0
        if args.action=="stop" and state["status"]=="running":
            (folder/"STOP").touch()
            print("Stop requested. Completed trials are safe.")
        print(state["status"],"active:",state["active"],"verified:",len(state["done"]),folder/"morning.md")
        return 0
    budget(args.hours)
    with exclusive(BASE/"session.lock"), awake():
        with exclusive(BASE/"worker.lock"):
            pass
        folder=fresh(args.quick,args.cpu) if args.action=="start" else latest(args.session)
        return run(folder,args.hours,args.cpu)


if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError,ValueError,RuntimeError) as error:
        sys.exit(str(error))
