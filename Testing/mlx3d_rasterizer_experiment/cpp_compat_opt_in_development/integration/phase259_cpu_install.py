"""Install the private wheel into a disposable pinned environment for CPU tests."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from qualification_common import HERE,command,digest,isolated_runtime,write_report
from run_phase259_practical_install import build


PROGRAM="""
import importlib.metadata as m
import json,runpy,sys
from pathlib import Path
import mlx.core as mx
mx.set_default_device(mx.cpu)
from mlx_gs.training import practical_session
assert Path(practical_session.__file__).is_relative_to(Path(sys.prefix))
for file in sys.argv[1:]:
    ns=runpy.run_path(file)
    import unittest
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(value)
        for value in ns.values() if isinstance(value,type) and issubclass(value,unittest.TestCase))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
print(json.dumps({d.metadata['Name']:d.version for d in m.distributions()}))
"""


def run(out):
    with TemporaryDirectory(prefix="splat-practical-cpu-install-") as directory:
        root=Path(directory)
        wheel=build(root)
        logs=root/"logs"
        logs.mkdir()
        with isolated_runtime(logs,with_mlx3d=False) as (py,_,env):
            for argv in ([py,"-m","pip","--isolated","install","--no-index","--no-deps",wheel],
                         [py,"-m","pip","check"]):
                rc,stdout,stderr=command(argv,cwd=root,env=env)
                if rc:
                    raise RuntimeError(stdout+stderr)
            tests=[HERE/"test_practical_checkpoint.py",HERE/"test_practical_population_cpu.py"]
            rc,stdout,stderr=command([py,"-I","-c",PROGRAM,*tests],cwd=root,env=env)
            if rc:
                raise RuntimeError(stdout+stderr)
            inventory=json.loads(stdout)
            print(stderr,flush=True)
        result=dict(status="PASS",scope="CPU-only installed tests; physical Metal smoke pending",
                    wheel=wheel.name,wheel_sha=digest(wheel),runtime=inventory,
                    tests={f.name:digest(f) for f in tests},test_count=5)
    write_report(out,result)
    print("INSTALLED_CPU_PASS",out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
