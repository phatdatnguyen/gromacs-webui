"""The sander entry point gmx_MMPBSA discovers on PATH."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import utils


class SanderRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)
        self.solver = self.job / "sander"
        self.cpptraj = self.job / "cpptraj"
        self.solver.write_text("""#!/usr/bin/env python3
from pathlib import Path
import os, sys
args = sys.argv
traj = Path(args[args.index('-y') + 1])
out = Path(args[args.index('-o') + 1])
status = int(os.environ.get('SOLVER_STATUS', '139'))
def record(local, original):
    return f'minimizing coord set # {local}\\n BOND = {original}\\nTDC {original}\\n'
if traj.name == 'traj.mdcrd':
    out.write_text('native header\\n' + record(1, 1) + 'minimizing coord set # 2\\n BOND = 999')
    sys.exit(status)
number = int(traj.read_text())
with open('replayed', 'a') as log:
    print(number, file=log)
if os.environ.get('BAD_FRAME') == str(number):
    sys.exit(139)
out.write_text('native header\\n' + record(1, number) + '   5.  TIMINGS\\n')
""")
        self.cpptraj.write_text("""#!/usr/bin/env python3
from pathlib import Path
import sys
if '-tl' in sys.argv:
    print('Frames: 3')
else:
    trajin, trajout, _ = sys.stdin.read().splitlines()
    _, source, first, last, stride = trajin.split()
    assert Path(source).read_text() == 'selected trajectory'
    assert first == last and stride == '1'
    Path(trajout.split()[1]).write_text(first)
""")
        for program in (self.solver, self.cpptraj):
            program.chmod(0o755)
        (self.job / "gb_decomp_com.mdin").write_text("&cntrl\n imin=5, gbsa=2, idecomp=2,\n/\n")
        (self.job / "traj.mdcrd").write_text("selected trajectory")

    def invoke(self, **settings):
        env = dict(os.environ, GMX_WEBUI_SANDER=str(self.solver),
                   GMX_WEBUI_CPPTRAJ=str(self.cpptraj), **settings)
        return subprocess.run([str(utils.PROJECT_ROOT / 'mmpbsa_tools/sander'), '-O',
                               '-i', 'gb_decomp_com.mdin', '-p', 'COM.prmtop', '-y', 'traj.mdcrd',
                               '-o', 'energy.out'], cwd=self.job, env=env, capture_output=True, text=True)

    def test_partial_frame_is_replaced_and_subsequent_frames_are_kept_in_order(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        text = (self.job / 'energy.out').read_text()
        self.assertEqual([line for line in text.splitlines() if line.startswith(' BOND')],
                         [' BOND = 1', ' BOND = 2', ' BOND = 3'])
        self.assertEqual(text.count('native header'), 1)
        self.assertEqual(text.count('TIMINGS'), 1)
        self.assertEqual((self.job / 'replayed').read_text().splitlines(), ['2', '3'])

    def test_persistent_failure_identifies_frame_and_does_not_skip_it(self):
        result = self.invoke(BAD_FRAME='2')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('COM.prmtop frame 2/3', result.stderr)
        self.assertEqual((self.job / 'replayed').read_text().splitlines(), ['2', '2'])

    def test_success_input_errors_and_termination_do_not_start_replay(self):
        for code in (0, 1, 143):
            result = self.invoke(SOLVER_STATUS=str(code))
            self.assertEqual(result.returncode, code)
            self.assertFalse((self.job / 'replayed').exists())

    def test_other_sander_calculations_run_directly(self):
        (self.job / 'gb_decomp_com.mdin').write_text('&cntrl\n imin=5, gbsa=0,\n/\n')
        self.assertEqual(self.invoke().returncode, 139)
        self.assertFalse((self.job / 'replayed').exists())
