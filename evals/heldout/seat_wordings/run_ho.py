import json,sys,os
sys.path.insert(0,os.getcwd())
import policy.local_vlm as m
h=json.load(open(sys.argv[1]))
out={}
for s in h:
    try: out[s["id"]]=[list(x) for x in m._detect_instruction_seat_order(s["instruction"])]
    except Exception as e: out[s["id"]]="ERR "+repr(e)
json.dump(out,open(sys.argv[2],"w"))
