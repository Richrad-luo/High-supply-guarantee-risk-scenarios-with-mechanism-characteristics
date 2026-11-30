import json
import sys
import time
from pathlib import Path

import env118_supply_guarantee_v2 as env

for filename in sys.argv[1:]:
    path = Path("result118_v2/cases") / filename
    record = json.loads(path.read_text(encoding="utf-8"))
    inputs = record["inputs"]
    start = time.time()
    result = env.solve_118_supply_guarantee(
        inputs["load"], inputs["wind"], inputs["solar"], inputs["portion"], mode=inputs["mode"],
        network=inputs["network"], ramp_enabled=inputs["ramp"],
        dispatch_loading_target=inputs["policy"],
        objective_levels=4 if inputs["full"] else 3, time_limit=600,
        return_dispatch=inputs["full"])
    output = path.with_suffix(".scip_retry.json")
    output.write_text(json.dumps(dict(inputs=inputs,result=result), indent=2), encoding="utf-8")
    print(filename, result["risk_optimal"], result["feasible"],
          result["f1_support"], result["eens"], round(time.time()-start, 1),
          result["status"], flush=True)
