# pmpp-v3

My top-ranked submissions to the [GPU MODE](https://www.gpumode.com) PMPP v3 leaderboards, written in Triton and Gluon with inline PTX.

## Kernels

- **conv2d**: [A100](conv2d/a100.py), [H100](conv2d/h100.py)
- **grayscale**: [A100](grayscale/a100.py), [H100](grayscale/h100.py)
- **matmul**: [A100](matmul/a100.py), [H100](matmul/h100.py), [B200](matmul/b200.py)
- **vectoradd**: [A100](vectoradd/a100.py), [H100](vectoradd/h100.py)

Each file is the exact `submission.py` behind a leaderboard entry, with the module docstring removed.
