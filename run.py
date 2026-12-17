#!/usr/bin/env python3
"""GpSimd rsqrt (tensor_scalar op0=rsqrt, engine=gpsimd): BOTH simulators (nki.simulate and the
compiler's simulation of the compiled program) compute np.reciprocal(np.sqrt(x)) -- rounded twice --
while the device computes something else (closer to correctly rounded). They differ by 1 ULP on
about 30 % of inputs. This is the one instruction (besides matmul) where the compiled-program
simulation does not predict the device's bits, and a decision taken on the last bit (picking the
larger of two candidates) goes differently on the device.
Also shown: nki.simulate returns exactly 0 for activation sin at x = float32(pi).

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import sys
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

P, W = 128, 512


@nki.jit
def gpsimd_rsqrt(x):
    a = nl.ndarray(x.shape, nl.float32, buffer=nl.sbuf)
    b = nl.ndarray(x.shape, nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x)
    nisa.tensor_scalar(dst=b, data=a, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    out = nl.ndarray(x.shape, nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=b)
    return out


@nki.jit
def act_sin(x):
    a = nl.ndarray(x.shape, nl.float32, buffer=nl.sbuf)
    b = nl.ndarray(x.shape, nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x)
    nisa.activation(dst=b, data=a, op=nl.sin)
    out = nl.ndarray(x.shape, nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=b)
    return out


def main():
    trn.header("GpSimd rsqrt: device vs both simulators; activation sin(pi) in nki.simulate")
    rng = np.random.default_rng(5)
    x = (2.0 ** rng.uniform(-20, 20, (P, W))).astype(np.float32)
    x[0, :4] = [2.0, 3.0, 5.0, 8.0]
    exact = (1 / np.sqrt(x.astype(np.float64))).astype(np.float32)
    twice = np.reciprocal(np.sqrt(x))
    sim = np.asarray(trn.simulate(gpsimd_rsqrt, x))
    neff, comp = trn.compile_trn2(gpsimd_rsqrt, x, simulate_compiled=True)
    comp = np.asarray(comp)
    dev = trn.Device(0)
    got = dev.run(neff, {"x": x})["output_0"]
    print(f"{x.size} inputs, 2^-20 .. 2^20")
    for name, v in (("device", got), ("nki.simulate", sim), ("compiled-program simulation", comp)):
        print(f"{name:28s}: correctly rounded {np.mean(v == exact) * 100:6.2f} %, "
              f"equal to np.reciprocal(np.sqrt(x)) {np.mean(v == twice) * 100:6.2f} %, max {int(trn.ulp_diff(v, exact).max())} ULP")
    print(f"x = 2, 3, 5, 8 -> device {got[0, :4].tolist()}\n                  sim    {sim[0, :4].tolist()}")
    differ = int((got != sim).sum())

    pi = np.full((P, 1), np.float32(np.pi), np.float32)
    sp = np.asarray(trn.simulate(act_sin, pi))[0, 0]
    neff2, _ = trn.compile_trn2(act_sin, pi)
    sd = dev.run(neff2, {"x": pi})["output_0"][0, 0]
    print(f"\nsin(float32(pi)): exact {np.sin(np.float64(np.float32(np.pi))):.6e}, device {sd:.6e}, nki.simulate {sp!r}")
    return trn.verdict(differ > 0, f"both simulators differ from the device on {differ}/{x.size} GpSimd rsqrt results")


if __name__ == "__main__":
    sys.exit(main())
