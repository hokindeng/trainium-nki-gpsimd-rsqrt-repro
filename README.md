# GpSimd rsqrt: both simulators differ from the device (and sin(pi) = 0 in nki.simulate)

**Area:** simulator vs device · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

`nisa.tensor_scalar(op0=nl.rsqrt, engine=gpsimd)`. Both `nki.simulate` and the compiled-program simulation return `np.reciprocal(np.sqrt(x))` (rounded twice). The device returns something else, closer to correctly rounded, and the two differ by 1 ULP on about 30 % of inputs. Apart from `nc_matmul`, this is the only instruction we found where the compiled-program simulation does not predict the device's bits. Separately, `nki.simulate` returns exactly 0 for `activation(sin)` at `float32(pi)`; the device returns -8.74e-08 (correct to a few ULP).

## Expected

The compiled-program simulation should model GpSimd rsqrt as the hardware computes it.

## Why it matters

A choice between candidates that ties to the last bit goes one way in both simulators and the other way on the device. We hit this as a real test failure: a kernel that passed both simulators failed on the device.

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
GpSimd rsqrt: device vs both simulators; activation sin(pi) in nki.simulate
65536 inputs, 2^-20 .. 2^20
device                      : correctly rounded  86.52 %, equal to np.reciprocal(np.sqrt(x))  70.46 %, max 1 ULP
nki.simulate                : correctly rounded  72.85 %, equal to np.reciprocal(np.sqrt(x)) 100.00 %, max 1 ULP
compiled-program simulation : correctly rounded  72.85 %, equal to np.reciprocal(np.sqrt(x)) 100.00 %, max 1 ULP
x = 2, 3, 5, 8 -> device [0.7071067690849304, 0.5773502588272095, 0.4472135901451111, 0.3535533845424652]
                  sim    [0.7071067690849304, 0.5773502588272095, 0.4472135901451111, 0.3535533845424652]

sin(float32(pi)): exact -8.742278e-08, device -8.742275e-08, nki.simulate np.float32(0.0)

VERDICT: REPRODUCED -- both simulators differ from the device on 19361/65536 GpSimd rsqrt results
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
