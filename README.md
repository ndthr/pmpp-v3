# pmpp-v3

My top-ranked submissions to the [GPU MODE](https://www.gpumode.com) PMPP v3 leaderboards, written in Triton and Gluon with inline PTX.

## Kernels

- **conv2d**: [A100](conv2d/a100.py), [H100](conv2d/h100.py)
- **grayscale**: [A100](grayscale/a100.py), [H100](grayscale/h100.py), [B200](grayscale/b200.py)
- **histogram**: [A100](histogram/a100.py), [H100](histogram/h100.py), [B200](histogram/b200.py)
- **matmul**: [A100](matmul/a100.py), [H100](matmul/h100.py), [B200](matmul/b200.py)
- **prefixsum**: [A100](prefixsum/a100.py), [H100](prefixsum/h100.py), [B200](prefixsum/b200.py)
- **sort**: [A100](sort/a100.py), [H100](sort/h100.py), [B200](sort/b200.py)
- **vectoradd**: [A100](vectoradd/a100.py), [H100](vectoradd/h100.py), [B200](vectoradd/b200.py)
- **vectorsum**: [A100](vectorsum/a100.py), [H100](vectorsum/h100.py), [B200](vectorsum/b200.py)
