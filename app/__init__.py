import os

# One math thread per process: OpenBLAS pre-allocates buffers per thread, which exhausts RAM when several
# worker processes start on a small machine. Must be set before numpy is first imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
