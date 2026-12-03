"""Portable CPU gate for asset layout, provenance, and paired campaign summaries."""
import ast
import io
import unittest
from pathlib import Path

from phase147_evidence import identity
from phase166_scene_inputs import FIELDS, load_manifest, ply_header
from qualification_common import HERE, ROOT, digest, invariants
from run_phase164_dense import RUNTIME, jobs as dense_jobs
from run_phase166_168_workloads import jobs, paired


class Campaign(unittest.TestCase):
    def test_qualified_source_and_python_syntax(self):
        self.assertEqual(digest(ROOT/"mlx_gs/renderer/experimental_m4.py"),RUNTIME)
        self.assertIn("fast_sha256",invariants())
        for name in ("run_phase164_dense.py","phase166_scene_inputs.py","run_phase166_168_workloads.py",
                     "run_phase169_install.py","audit_phase170_campaign.py"):
            ast.parse((HERE/name).read_text(),filename=name)

    def test_matrix_is_unique_and_counterbalanced(self):
        for phase,matrix in (("164",dense_jobs("164")),("166",jobs("166")),
                             ("167",jobs("167")),("168",jobs("168"))):
            with self.subTest(phase=phase):
                self.assertEqual(len({identity(job) for job in matrix}),len(matrix))
        self.assertEqual(len(dense_jobs("164")),16)
        self.assertEqual(len(jobs("166")),8)
        self.assertEqual(len(load_manifest()),2)
        self.assertEqual(len(jobs("168")),10)

    def test_ply_header_is_fail_closed(self):
        fields=sum(FIELDS.values(),())
        head=b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        cols=b"".join(f"property float {field}\n".encode() for field in fields)
        self.assertEqual(ply_header(io.BytesIO(head+cols+b"end_header\n")),(1,list(fields)))
        for payload in (head+cols,head+b"end_header\n",
                        head+cols+b"property float x\nend_header\n",
                        head+cols+b"element face 1\nend_header\n"):
            with self.assertRaises(ValueError):
                ply_header(io.BytesIO(payload))

    def test_pairing_rejects_changed_pixels(self):
        tags=("one","two","three")
        row={"job":{"workload":"x","block":0},
             "output_checksums":{name:"a"*64 for name in tags},
             "frames":[{"tag":name,"segment":"p","wall_ms":1.0} for name in tags]}
        self.assertEqual(paired(row,row)["frame_pairs"],3)
        wrong={**row,"output_checksums":{**row["output_checksums"],"one":"b"*64}}
        with self.assertRaisesRegex(ValueError,"RGB mismatch"):
            paired(row,wrong)


if __name__=="__main__":
    unittest.main()
