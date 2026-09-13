# Doppler Radar Simulator

A software-only simulation of a pulse-Doppler radar's signal processing chain, built in Python. Given a target's true range and velocity, the simulator generates a realistic noisy radar return and then **recovers that range and velocity purely from the signal** — the same way a real radar receiver would.

## What it does

1. **Generates a transmitted chirp pulse** — a Linear FM (LFM) waveform that sweeps in frequency over time. This is the standard radar transmit signal, chosen because it enables *pulse compression*: a long pulse (good detection energy) can still resolve to a short, sharp peak after processing (good range resolution).

2. **Simulates a moving target's echo** — takes the transmitted pulse and creates a receive signal that has been:
   - **Delayed in time**, based on the target's range (round-trip travel time)
   - **Frequency-shifted (Doppler)**, based on the target's velocity
   - **Corrupted with noise**, to mimic a real receiver

3. **Recovers range via matched filtering** — correlates the noisy received signal against the known transmitted pulse. The correlation peak's position in time reveals the round-trip delay, and hence the range.

4. **Recovers velocity via Doppler FFT** — across a train of pulses, the target's motion causes the matched filter's peak value to slowly rotate in phase from pulse to pulse. An FFT across this "slow time" sequence reveals the Doppler frequency, and hence the velocity.

5. **Builds a 2D Range-Doppler map** — repeats the matched filter across *every* range bin for *every* pulse, then FFTs across pulses at every range bin independently. The result is a 2D image (range vs. velocity) where the target appears as a distinct bright spot — the standard visualization used in real radar systems.

## Files

| File | Purpose |
|---|---|
| `radar_pipeline.py` | Main consolidated pipeline — run this for a single target scenario (prints range/velocity estimates, saves a 4-panel summary plot) |
| `05_range_doppler_map.py` | Builds the full 2D range-Doppler map (imports functions from `radar_pipeline.py`) |
| `01_chirp.py` – `04_velocity_doppler.py` | Original step-by-step scripts, kept for reference/learning |

## How to run

```bash
python3 radar_pipeline.py          # single target: range + velocity estimate, 4-panel plot
python3 05_range_doppler_map.py    # full 2D range-Doppler map
```

Change the scenario by editing the parameters at the top of `radar_pipeline.py`:
```python
R_true = 3000          # target range (m)
v_true = 30             # target velocity (m/s)
noise_power = 0.05      # receiver noise power
```

## Example results

With `R_true = 3000 m`, `v_true = 30 m/s`:

```
TRUE:      range = 3000 m,      velocity = 30 m/s
ESTIMATED: range = 3000.0 m,  velocity = 30.47 m/s
Range error:    0.00 m
Velocity error: 0.47 m/s
```

**Pipeline overview** (noisy echo → matched filter → slow-time signal → Doppler spectrum):

![Pipeline](radar_pipeline.png)

**Range-Doppler map** (target appears as a bright spot at its true range/velocity):

![Range-Doppler Map](05_range_doppler_map.png)

## Key concepts demonstrated

- **Pulse compression** via LFM chirp waveforms
- **Matched filtering** for optimal detection in noise (maximizes peak signal-to-noise ratio, per the classical $2E/N_0$ result)
- **Fast time vs. slow time** — the two-timescale structure underlying all pulse-Doppler radar processing (within-pulse delay → range; across-pulse phase → velocity)
- **The stop-and-hop approximation** — treating the target as stationary during each pulse's transmit/receive, valid when the target's motion per pulse is much smaller than one range sample
- **Range-Doppler map generation** — the standard 2D output format used in real radar systems

## Possible extensions

- Multiple simultaneous targets at different ranges/velocities
- Performance analysis: accuracy vs. noise level, range resolution vs. bandwidth
- Range migration handling for fast-moving targets (Keystone transform)
- Constant False Alarm Rate (CFAR) detection on the range-Doppler map