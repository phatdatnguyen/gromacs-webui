"""Launch gmx_MMPBSA in its own environment for serial or MPI analysis."""
import math
import runpy
import sys

from GMXMMPBSA import __version__, utils


def correlated_std(first, second):
    # sqrt(a² + b² - 2ab) can take the square root of a negative rounding error.
    return abs(first - second)


if __name__ == "__main__":
    sys.argv = sys.argv[1:]
    if sys.argv[-1] != "MPI":
        # Upstream imports native MPI just to query size before choosing this
        # same serial communicator. Initializing native MPI before spawning
        # GROMACS tools can destabilize topology conversion on single-rank runs.
        import mpi4py
        from GMXMMPBSA.fake_mpi import MPI
        MPI.COMM_WORLD.size = MPI.COMM_WORLD.Get_size()
        mpi4py.MPI = MPI
    if __version__.lstrip("v") == "1.6.3":
        utils.get_corrstd = correlated_std
        # make_top imports this helper when the CLI starts. Use the standard
        # Euclidean distance on ParmEd coordinates for "within" selections.
        utils.get_dist = math.dist
    runpy.run_path(sys.argv[0], run_name="__main__")
