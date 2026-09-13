import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import chirp, hilbert, correlate


# =============================================================
# SCENARIO PARAMETERS - change these to experiment
# =============================================================
R_true = 3000          # target range (m)
v_true = 30             # target velocity (m/s), positive = moving away
noise_power = 0.05      # receiver noise power

# =============================================================
# RADAR / WAVEFORM PARAMETERS
# =============================================================
fs = 20e6               # sample rate (Hz)
T_pulse = 50e-6          # single pulse duration (s)
B = 5e5                  # chirp bandwidth (Hz)
fc = 10e9                # radar carrier frequency (Hz) - X-band
c = 3e8                  # speed of light (m/s)

T_window = 100e-6        # receive window per pulse (s) - must be > T_pulse
N_pulses = 64             # number of pulses in the burst (for Doppler/velocity)
PRI = 200e-6              # Pulse Repetition Interval (s) - must be > T_window


# =============================================================
# FUNCTIONS - each piece of the pipeline as a reusable function
# =============================================================

def generate_tx_pulse():
    """Generate the transmitted LFM chirp pulse (fast-time)."""
    t_pulse = np.arange(0, T_pulse, 1 / fs)
    tx_pulse = chirp(t_pulse, f0=0, f1=B, t1=T_pulse, method='linear')
    tx_analytic = hilbert(tx_pulse)
    return t_pulse, tx_analytic


def simulate_pulse_train(t_pulse, tx_analytic, R, v):
    """
    Simulate N_pulses worth of noisy received echoes for a target at
    range R (m) and velocity v (m/s). Returns a list of rx_noisy arrays,
    one per pulse, plus the true delay_samples used (same for every
    pulse - the "stop-and-hop" approximation, valid since range change
    per PRI is far less than one sample here).
    """
    wavelength = c / fc
    tau = (2 * R) / c
    delay_samples = round(tau * fs)
    f_doppler = (2 * v) / wavelength

    t_rx = np.arange(0, T_window, 1 / fs)
    rx_pulses = []

    for m in range(N_pulses):
        # Fast-time Doppler shift (within this pulse)
        doppler_shifted_pulse = tx_analytic * np.exp(1j * 2 * np.pi * f_doppler * t_pulse)
        # Slow-time phase (accumulated motion since pulse 0)
        slow_time_phase = np.exp(1j * 2 * np.pi * f_doppler * (m * PRI))
        pulse_this_round = doppler_shifted_pulse * slow_time_phase

        rx = np.zeros(len(t_rx), dtype=complex)
        end_idx = delay_samples + len(pulse_this_round)
        rx[delay_samples:end_idx] = pulse_this_round

        noise = (np.random.randn(len(rx)) + 1j * np.random.randn(len(rx))) * np.sqrt(noise_power / 2)
        rx_pulses.append(rx + noise)

    return rx_pulses, delay_samples, f_doppler, t_rx


def matched_filter_range(rx_pulses, tx_analytic, t_rx):
    """
    Run the matched filter on the FIRST pulse to estimate range, and
    return the full matched-filter output (for plotting) along with
    the estimated range and the index of the detected peak.
    """
    mf_output = correlate(rx_pulses[0], tx_analytic, mode='full')
    lag_zero_index = len(tx_analytic) - 1

    mf_magnitude = np.abs(mf_output)
    peak_index = np.argmax(mf_magnitude)

    peak_delay_samples = peak_index - lag_zero_index
    peak_delay_time = peak_delay_samples / fs
    R_estimated = (peak_delay_time * c) / 2

    return mf_output, lag_zero_index, peak_index, R_estimated


def doppler_velocity(rx_pulses, tx_analytic, peak_index):
    """
    Matched-filter EVERY pulse, grab the complex value at the known
    range peak from each, then FFT that "slow time" sequence to
    estimate the Doppler frequency and hence velocity.
    """
    wavelength = c / fc
    slow_time_signal = np.zeros(N_pulses, dtype=complex)

    for m, rx in enumerate(rx_pulses):
        mf_output = correlate(rx, tx_analytic, mode='full')
        slow_time_signal[m] = mf_output[peak_index]

    doppler_fft = np.fft.fftshift(np.fft.fft(slow_time_signal))
    freq_axis = np.fft.fftshift(np.fft.fftfreq(N_pulses, d=PRI))

    peak_bin = np.argmax(np.abs(doppler_fft))
    f_doppler_est = freq_axis[peak_bin]
    v_est = (f_doppler_est * wavelength) / 2

    return slow_time_signal, doppler_fft, freq_axis, f_doppler_est, v_est


# =============================================================
# MAIN PIPELINE
# =============================================================
if __name__ == "__main__":
    # Step 1: transmitted pulse
    t_pulse, tx_analytic = generate_tx_pulse()

    # Step 2: simulate the target's pulse train of noisy echoes
    rx_pulses, delay_samples, f_doppler_true, t_rx = simulate_pulse_train(t_pulse, tx_analytic, R_true, v_true)

    # Step 3: matched filter -> range
    mf_output, lag_zero_index, peak_index, R_estimated = matched_filter_range(rx_pulses, tx_analytic, t_rx)

    # Step 4: Doppler FFT -> velocity
    slow_time_signal, doppler_fft, freq_axis, f_doppler_est, v_est = doppler_velocity(
        rx_pulses, tx_analytic, peak_index
    )

    # ---- Print results ----
    print("=" * 50)
    print(f"TRUE:      range = {R_true} m,      velocity = {v_true} m/s")
    print(f"ESTIMATED: range = {R_estimated:.1f} m,  velocity = {v_est:.2f} m/s")
    print(f"Range error:    {abs(R_true - R_estimated):.2f} m")
    print(f"Velocity error: {abs(v_true - v_est):.2f} m/s")
    print("=" * 50)

    # ---- Plots ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Received echo (first pulse)
    axes[0, 0].plot(t_rx * 1e6, np.real(rx_pulses[0]))
    axes[0, 0].set_title("Received Echo (pulse 0, noisy)")
    axes[0, 0].set_xlabel("Time (microseconds)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].grid(True)

    # Matched filter output -> range
    mf_time_axis = (np.arange(len(mf_output)) - lag_zero_index) / fs
    axes[0, 1].plot(mf_time_axis * 1e6, np.abs(mf_output))
    axes[0, 1].axvline((peak_index - lag_zero_index) / fs * 1e6, color='r', linestyle='--',
                        label=f"R_est={R_estimated:.0f} m")
    axes[0, 1].set_title("Matched Filter Output -> Range")
    axes[0, 1].set_xlabel("Time (microseconds)")
    axes[0, 1].set_ylabel("Correlation magnitude")
    axes[0, 1].set_xlim(0, T_window * 1e6)
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Slow-time signal
    axes[1, 0].plot(np.arange(N_pulses), np.real(slow_time_signal), 'o-', label='Real')
    axes[1, 0].plot(np.arange(N_pulses), np.imag(slow_time_signal), 'o-', label='Imag')
    axes[1, 0].set_title("Slow-Time Signal (peak per pulse)")
    axes[1, 0].set_xlabel("Pulse number")
    axes[1, 0].set_ylabel("Amplitude")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Doppler spectrum -> velocity
    axes[1, 1].plot(freq_axis, np.abs(doppler_fft))
    axes[1, 1].axvline(f_doppler_est, color='r', linestyle='--',
                        label=f"v_est={v_est:.1f} m/s")
    axes[1, 1].set_title("Doppler Spectrum -> Velocity")
    axes[1, 1].set_xlabel("Doppler Frequency (Hz)")
    axes[1, 1].set_ylabel("Magnitude")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig("radar_pipeline.png", dpi=120)
    print("Saved plot to radar_pipeline.png")