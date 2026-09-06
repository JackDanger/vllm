import json, gzip, glob, sys, os
from collections import defaultdict

def load(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)

def analyze(path):
    d = load(path)
    evs = d.get("traceEvents", d) if isinstance(d, dict) else d
    xs = [e for e in evs if e.get("ph") == "X" and "dur" in e]
    if not xs:
        print("  no X events"); return
    # classify device vs host by category
    dev_cats = {"kernel", "gpu_memcpy", "gpu_memset", "Kernel"}
    dev = [e for e in xs if e.get("cat") in dev_cats]
    host = [e for e in xs if e.get("cat") not in dev_cats]
    t0 = min(e["ts"] for e in xs); t1 = max(e["ts"] + e["dur"] for e in xs)
    wall = t1 - t0
    # merge device intervals for active-time
    ivs = sorted((e["ts"], e["ts"] + e["dur"]) for e in dev)
    active = 0; cs = ce = None
    for s, e in ivs:
        if cs is None: cs, ce = s, e
        elif s <= ce: ce = max(ce, e)
        else: active += ce - cs; cs, ce = s, e
    if cs is not None: active += ce - cs
    print("  wall=%.1fms  gpu_active=%.1fms  gpu_IDLE=%.1f%%  (%d dev evts, %d host)" %
          (wall/1e3, active/1e3, 100*(1-active/wall) if wall else 0, len(dev), len(host)))
    # top device ops
    dg = defaultdict(float)
    for e in dev: dg[e.get("name","?")] += e["dur"]
    print("  -- top GPU kernels (total ms) --")
    for n,v in sorted(dg.items(), key=lambda x:-x[1])[:10]:
        print("     %8.1f  %s" % (v/1e3, n[:70]))
    # host ops of interest
    hg = defaultdict(float)
    for e in host: hg[e.get("name","?")] += e["dur"]
    print("  -- top HOST ops (total ms) --")
    for n,v in sorted(hg.items(), key=lambda x:-x[1])[:12]:
        print("     %8.1f  %s" % (v/1e3, n[:70]))
    # sync / collective / copy signatures
    print("  -- sync/collective/copy signatures --")
    key = ("nccl","allreduce","all_reduce","c10d","Synchronize","synchronize","Memcpy","memcpy","DtoH","hipMemcpy","Wait","barrier")
    sg = defaultdict(float)
    for e in xs:
        nm = e.get("name","")
        if any(k in nm for k in key): sg[nm] += e["dur"]
    for n,v in sorted(sg.items(), key=lambda x:-x[1])[:12]:
        print("     %8.1f  %s" % (v/1e3, n[:70]))

for p in sorted(glob.glob(sys.argv[1])):
    print("===", os.path.basename(p), "===")
    try: analyze(p)
    except Exception as ex: print("  ERR", ex)
