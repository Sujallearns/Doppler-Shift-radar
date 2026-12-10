import numpy as np
import matplotlib.pyplot as plt

from radar_pipeline import (
    fs, T_pulse, B, fc, c, T_window, N_pulses, PRI,
    generate_tx_pulse, simulate_pulse_train, matched_filter_range, doppler_velocity
)

# =============================================================
# STEP 1: Empirically estimate measurement noise (R_meas)
# =============================================================
# We run the existing pipeline many times at a FIXED true range/velocity
# and look at how much R_estimated / v_est scatter around the truth.
# That scatter IS our measurement noise.

def estimate_measurement_noise(R_true, v_true, n_trials=60):
    t_pulse, tx_analytic = generate_tx_pulse()
    R_ests, v_ests = [], []

    for _ in range(n_trials):
        rx_pulses, delay_samples, f_doppler_true, t_rx = simulate_pulse_train(
            t_pulse, tx_analytic, R_true, v_true
        )
        mf_output, lag_zero_index, peak_index, R_estimated = matched_filter_range(
            rx_pulses, tx_analytic, t_rx
        )
        _, _, _, _, v_est = doppler_velocity(rx_pulses, tx_analytic, peak_index)
        R_ests.append(R_estimated)
        v_ests.append(v_est)

    R_ests = np.array(R_ests)
    v_ests = np.array(v_ests)

    var_R = np.var(R_ests)
    var_v = np.var(v_ests)
    cov_Rv = np.cov(R_ests, v_ests)[0, 1]

    R_meas = np.array([[var_R, cov_Rv],
                        [cov_Rv, var_v]])
    return R_meas, R_ests, v_ests


# =============================================================
# STEP 2: Kalman filter (constant-velocity model)
# =============================================================

class KalmanTracker:
    def __init__(self, x0, P0, dt, sigma_a2):
        self.x = x0.reshape(2, 1)          # state [R, v]
        self.P = P0                        # 2x2 covariance
        self.dt = dt
        self.F = np.array([[1, dt],
                            [0, 1]])
        # discretized white-noise-acceleration process noise
        self.Q = sigma_a2 * np.array([
            [dt**4 / 4, dt**3 / 2],
            [dt**3 / 2, dt**2]
        ])
        self.H = np.eye(2)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x, self.P

    def update(self, z, R_meas):
        z = z.reshape(2, 1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R_meas
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(2)
        self.P = (I - K @ self.H) @ self.P
        return self.x, self.P


# =============================================================
# STEP 3: Simulate a moving target over several CPIs and track it
# =============================================================

if __name__ == "__main__":
    R0 = 3000.0     # starting range (m)
    v0 = 30.0       # true velocity (m/s), constant in this run
    n_steps = 20    # number of CPIs (measurement updates)
    dt = N_pulses * PRI   # time for one full CPI (one measurement)

    print(f"Time per CPI (dt) = {dt*1e3:.3f} ms")

    # ---- Empirically estimate measurement noise near the expected scenario ----
    R_meas, R_ests_cal, v_ests_cal = estimate_measurement_noise(R0, v0, n_trials=60)
    print("Estimated measurement noise covariance (R_meas):")
    print(R_meas)

    # ---- Choose process noise (how much we expect the target to maneuver) ----
    sigma_a2 = 0.5   # (m/s^2)^2 -- modest maneuvering allowance; tune per scenario

    # ---- Initialize tracker ----
    x0 = np.array([R0, v0])            # start with a reasonable guess
    P0 = np.diag([R_meas[0, 0] * 4, R_meas[1, 1] * 4])   # start less confident than steady-state
    tracker = KalmanTracker(x0, P0, dt, sigma_a2)

    t_pulse, tx_analytic = generate_tx_pulse()

    R_true_hist, v_true_hist = [], []
    R_meas_hist, v_meas_hist = [], []
    R_kf_hist, v_kf_hist = [], []

    R_true, v_true = R0, v0

    for step in range(n_steps):
        # (optional) simulate a mild maneuver halfway through, to see the filter react
        if step == 10:
            v_true += 5.0   # target speeds up

        # true range advances according to true velocity over one CPI
        R_true = R_true + v_true * dt

        # ---- get a noisy measurement from the actual pipeline ----
        rx_pulses, delay_samples, f_doppler_true, t_rx = simulate_pulse_train(
            t_pulse, tx_analytic, R_true, v_true
        )
        mf_output, lag_zero_index, peak_index, R_estimated = matched_filter_range(
            rx_pulses, tx_analytic, t_rx
        )
        _, _, _, _, v_est = doppler_velocity(rx_pulses, tx_analytic, peak_index)

        # ---- Kalman predict + update ----
        tracker.predict()
        x_kf, P_kf = tracker.update(np.array([R_estimated, v_est]), R_meas)

        R_true_hist.append(R_true)
        v_true_hist.append(v_true)
        R_meas_hist.append(R_estimated)
        v_meas_hist.append(v_est)
        R_kf_hist.append(x_kf[0, 0])
        v_kf_hist.append(x_kf[1, 0])

    steps = np.arange(n_steps)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(steps, R_true_hist, 'k-', label="True range")
    axes[0].plot(steps, R_meas_hist, 'r.', label="Raw measurement (per CPI)")
    axes[0].plot(steps, R_kf_hist, 'b-', label="Kalman estimate")
    axes[0].set_title("Range vs. CPI")
    axes[0].set_xlabel("CPI number")
    axes[0].set_ylabel("Range (m)")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(steps, v_true_hist, 'k-', label="True velocity")
    axes[1].plot(steps, v_meas_hist, 'r.', label="Raw measurement (per CPI)")
    axes[1].plot(steps, v_kf_hist, 'b-', label="Kalman estimate")
    axes[1].set_title("Velocity vs. CPI")
    axes[1].set_xlabel("CPI number")
    axes[1].set_ylabel("Velocity (m/s)")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("kalman_tracking_result.png", dpi=120)
    print("Saved plot to kalman_tracking_result.png")

    rmse_R_raw = np.sqrt(np.mean((np.array(R_meas_hist) - np.array(R_true_hist))**2))
    rmse_R_kf = np.sqrt(np.mean((np.array(R_kf_hist) - np.array(R_true_hist))**2))
    rmse_v_raw = np.sqrt(np.mean((np.array(v_meas_hist) - np.array(v_true_hist))**2))
    rmse_v_kf = np.sqrt(np.mean((np.array(v_kf_hist) - np.array(v_true_hist))**2))

    print(f"Range RMSE  -- raw: {rmse_R_raw:.2f} m   |  Kalman: {rmse_R_kf:.2f} m")
    print(f"Velocity RMSE -- raw: {rmse_v_raw:.2f} m/s |  Kalman: {rmse_v_kf:.2f} m/s")
