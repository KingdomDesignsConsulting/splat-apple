"""Observe the first real multi-row Room worklist in a guarded CLI child."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def main():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from phase140_gpu_lease import require_inherited_lease
    from qualification_common import write_report
    from run_phase380_directional_room_restart import LIMIT, V4, checkpoint_identity, inputs

    fd=require_inherited_lease()
    from mlx_gs.training import directional_mean
    from phase291_320.phase376_count_active_updates import observe, require

    descriptor,storage,spec=inputs()
    require(len(sys.argv)>=3 and sys.argv[2]=="--","Expected telemetry path and public CLI arguments")
    path=Path(sys.argv[1])
    args=sys.argv[3:]
    require(not path.exists() and args[args.index("--descriptor")+1]==str(descriptor) and
            args[args.index("--prepared")+1]==str(storage),"Observed Room inputs differ")
    native=directional_mean._selected_worklist
    rows=[]

    def observe_rows(*args,**kwargs):
        result=native(*args,**kwargs)
        if not rows and len(result[0]):
            rows.extend(np.flatnonzero(np.diff(result[2])).tolist())
        return result

    with patch.object(directional_mean,"_selected_worklist",observe_rows):
        telemetry=observe(args,spec,checkpoint_identity(V4),LIMIT)
    require(require_inherited_lease()==fd and telemetry["first_active_step"]==1 and rows==[298,2209],
            "Room first update did not take the expected multi-row directional branch")
    write_report(path,dict(telemetry,first_selected_rows=rows))


if __name__=="__main__":
    main()
