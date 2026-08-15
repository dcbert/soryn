# Glossary

Hostile-to-ambiguity definitions. If the UI and this file disagree, the UI is wrong.

---

## Compute

**GPU busy %** (`nvmlDeviceGetUtilizationRates.gpu`)
: Percent of the sample window during which **any** kernel was executing. It is not SM activity, not occupancy, not MFU, not “how well the model is written”. Label it **GPU busy**. Never “util” alone.

**SM (Streaming Multiprocessor)**
: The GPU’s compute building block. Tens to hundreds per chip. Work is scheduled onto SMs as warps.

**SM activity** (GPM `smutil` / DCGM `DCGM_FI_PROF_SM_ACTIVE`)
: Fraction of cycles an SM had at least one warp assigned, averaged across SMs. Closer to “are the SMs actually working” than GPU busy %. Still not MFU.

**SM occupancy** (GPM / DCGM)
: Resident warps / maximum warps per SM. Low occupancy + high busy can mean launch config or register pressure, not “the GPU is fine”.

**Tensor pipe / HMMA / DFMA / IMMA**
: Hardware matrix pipes. Activity means Tensor Cores are doing *something*. It is **not** Model FLOPs Utilization.

**MFU (Model FLOPs Utilization)**
: Achieved FLOPs / peak FLOPs for a known model + precision + official peak. Requires counting operations (app or profiler). **Soryn will not compute MFU from NVML.**

**Prefill**
: Prompt processing. Many tokens in parallel. Often compute- / tensor-heavy.

**Decode**
: Autoregressive token generation. Often memory-bandwidth bound at small batch. NVML cannot *prove* decode; insights may say it *looks like* decode.

---

## Memory

**VRAM / framebuffer**
: Device memory. Used + free (+ reserved on memory-info v2) ≈ total. This is **capacity**, not bandwidth.

**Reserved VRAM**
: Driver / context / allocator holdback. **Not** CPU offload.

**BAR1**
: Host-visible aperture onto GPU memory. High BAR1 is not offload.

**Mem-ctrl % / DRAM activity**
: Time the memory controller / DRAM interface was active. This is **bandwidth pressure**, not fullness. Pair with VRAM bytes. Never call it “memory util” in the UI.

**KV cache**
: Per-request key/value tensors that grow with context × layers × batch. The usual reason VRAM climbs during long inference. Invisible to NVML as a named pool.

**Offload**
: Weights, activations, or KV living in host RAM (or disk) and moving over PCIe (or C2C). Diagnosed by a **conjunction** of signals, never by VRAM alone.

**ASPM**
: Active State Power Management. Idle GPUs often downshift PCIe to Gen1/2. That is not a bad slot.

---

## Interconnect

**PCIe current gen/width**
: Negotiated **now**. Will drop when idle.

**PCIe max gen/width** (`GetMaxPcieLinkGeneration` / `Width`)
: Best the **device and this system** can do. Theoretical % uses this, not the idle gen.

**GPU-max gen** (`GetGpuMaxPcieLinkGeneration`)
: What the GPU silicon can do, ignoring the slot. Can exceed the slot. Do not use for “% of my pipe”.

**NVML PCIe throughput** (`GetPcieThroughput`)
: Bytes over a **~20 ms** window, 1 KB granularity, KB/s. A spike is not a sustained tax.

**GPM PCIe TX/RX**
: MiB/s over the GPM sample interval (typically the UI poll, ≥ 100 ms). Better for “sustained”. Different units from NVML classic.

**Theoretical PCIe GB/s**
: Unidirectional payload after encoding (Gen1/2 8b/10b; Gen3–5 128b/130b; Gen6 Flit). A **ceiling**, not memcpy reality (~70–85% is common).

**NVLink**
: GPU–GPU fabric, far above PCIe. Present on some datacenter / pro cards, not on typical GeForce.

**P2P**
: Peer-to-peer access (NVLink or PCIe). If false, ranks copy via host memory.

**C2C (NVLink-C2C)**
: CPU–GPU coherent link on Grace Hopper / Grace Blackwell. ~900 GB/s class. Offload there is not a PCIe tax. Soryn must not call C2C traffic “PCIe offload” if we ever see those platforms.

---

## Power and clocks

**Throttle reasons**
: Bitmask: idle, sw power cap, hw slowdown, sw/hw thermal, power brake, etc. Hardware leaving performance on the table. Outranks software advice.

**TDP / enforced power limit**
: Cap the driver is enforcing. Draw / limit is headroom, not efficiency.

---

## Host

**psutil CPU %**
: Host scheduler busy. First sample after prime can be 0.

**Load average**
: Linux runnable-queue heuristic. Missing on Windows — show `—`.

**Disk R/W**
: Counter delta / dt. First interval after start may be 0. Dataset and checkpoint killer.

---

## Tooling

**NVML**
: Driver library. No daemon. Primary collector.

**GPM (GPU Performance Metrics)**
: NVML subsystem. Two samples ≥ ~100 ms. Officially Hopper+ **fully supported devices**. **Probe at runtime.** GeForce may return NOT_SUPPORTED.

**DCGM**
: Datacenter daemon + library. PROF fields, MIG, NVSwitch, health. Optional Phase 3. Not required for v1.

**MIG**
: Hardware partition of one GPU into instances. Utilization queries are limited on MIG; use instance handles.

**nvitop / nvtop**
: Best-in-class *device* TUIs. Soryn is a *workload doctor* on top of the same sensors, not a clone.

---

## Insight language

**Confidence**
: `high` only when two independent signals agree. Otherwise `medium` or do not fire.

**Sustained**
: Holds for N consecutive samples (default N = 3 at 1 s). One PCIe 20 ms window is not sustained.

**Tune vs buy**
: Software knob or hardware ceiling. Never both while a throttle bit is set.
