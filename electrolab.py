import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy import signal as sig

# --- Page config (must be first Streamlit call) ---
st.set_page_config(
    page_title="ElectroLab | ECE Toolkit",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Styling ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; }
    div[data-testid="stMetric"] { background: linear-gradient(135deg, #1e1e2e 0%, #2a2a3e 100%);
        padding: 1rem; border-radius: 12px; border: 1px solid #3d3d5c;
    }
    h1 { letter-spacing: -0.02em; }
    </style>
    """,
    unsafe_allow_html=True,
)


def generate_waveform(
    kind: str,
    t: np.ndarray,
    freq_hz: float,
    amplitude: float,
    phase_deg: float,
) -> np.ndarray:
    """Return a periodic waveform sampled at times t (seconds)."""
    w = 2.0 * np.pi * freq_hz * t + np.deg2rad(phase_deg)
    if kind == "Sine":
        return amplitude * np.sin(w)
    if kind == "Square":
        return amplitude * sig.square(w)
    if kind == "Triangle":
        return amplitude * sig.sawtooth(w, width=0.5)
    if kind == "Sawtooth":
        return amplitude * sig.sawtooth(w, width=1.0)
    raise ValueError(f"Unknown waveform: {kind}")


def single_sided_fft_magnitude(y: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Single-sided magnitude spectrum (linear, not dB)."""
    n = len(y)
    yf = np.fft.rfft(y - np.mean(y))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = (2.0 / n) * np.abs(yf)
    if n > 0:
        mag[0] = mag[0] / 2.0  # DC bin
    return freqs, mag


def page_signals() -> None:
    st.subheader("Waveform & spectrum")
    st.caption(
        "Explore time-domain signals and their **FFT** — core ideas from signals & systems."
    )

    c1, c2 = st.columns([1, 2])
    with c1:
        wave = st.selectbox("Waveform", ["Sine", "Square", "Triangle", "Sawtooth"])
        f_hz = st.slider("Frequency (Hz)", 1.0, 5000.0, 440.0, 1.0)
        amp = st.slider("Amplitude (V)", 0.1, 5.0, 1.0, 0.1)
        phase = st.slider("Phase (deg)", 0.0, 360.0, 0.0, 1.0)
        fs = st.slider("Sampling rate (Hz)", 1000.0, 200_000.0, 20_000.0, 500.0)
        duration = st.slider("Duration (ms)", 1.0, 200.0, 50.0, 1.0) / 1000.0

    t = np.arange(0.0, duration, 1.0 / fs)
    y = generate_waveform(wave, t, f_hz, amp, phase)
    freqs, mag = single_sided_fft_magnitude(y, fs)

    with c2:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
        fig.patch.set_facecolor("#0e0e14")
        for ax in (ax1, ax2):
            ax.set_facecolor("#16161e")
            ax.tick_params(colors="#c8c8d0")
            ax.spines["bottom"].set_color("#4a4a5c")
            ax.spines["top"].set_color("#4a4a5c")
            ax.spines["left"].set_color("#4a4a5c")
            ax.spines["right"].set_color("#4a4a5c")
            ax.xaxis.label.set_color("#c8c8d0")
            ax.yaxis.label.set_color("#c8c8d0")
            ax.title.set_color("#eaeaf0")

        ax1.plot(t * 1000.0, y, color="#7dd3fc", linewidth=1.2)
        ax1.set_xlabel("Time (ms)")
        ax1.set_ylabel("Amplitude (V)")
        ax1.set_title("Time domain")
        ax1.grid(True, alpha=0.25, color="#6b6b80")

        ax2.plot(freqs, mag, color="#a78bfa", linewidth=1.0)
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("|FFT| (linear)")
        ax2.set_title("Single-sided magnitude spectrum")
        ax2.set_xlim(0, min(fs / 2, max(5000.0, f_hz * 5)))
        ax2.grid(True, alpha=0.25, color="#6b6b80")

        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

    st.info(
        "Nyquist: sampling rate should exceed **2×** the highest frequency "
        f"component (~{2 * f_hz:.0f} Hz for your fundamental). Your fs = **{fs:.0f} Hz**."
    )


def page_circuits() -> None:
    st.subheader("Passive DC circuits")
    st.caption("Quick checks for **Ohm’s law**, **voltage dividers**, and **equivalent resistance**.")

    tab1, tab2, tab3 = st.tabs(["Ohm’s law", "Voltage divider", "R series / parallel"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            v = st.number_input("Voltage V (V)", min_value=0.0, value=12.0, format="%.4f")
        with c2:
            r = st.number_input("Resistance R (Ω)", min_value=1e-9, value=1000.0, format="%.6f")
        if r > 0:
            i_a = v / r
            p_w = v * v / r
            m1, m2, m3 = st.columns(3)
            m1.metric("Current I = V/R", f"{i_a:.6f} A")
            m2.metric("Power P = V²/R", f"{p_w:.6f} W")
            m3.metric("Power P = I²R", f"{i_a * i_a * r:.6f} W")

    with tab2:
        c1, c2, c3 = st.columns(3)
        with c1:
            vin = st.number_input("Vin (V)", min_value=0.0, value=5.0, key="vd_vin")
        with c2:
            r1 = st.number_input("R1 (Ω)", min_value=1e-9, value=1000.0, key="vd_r1")
        with c3:
            r2 = st.number_input("R2 (Ω)", min_value=1e-9, value=1000.0, key="vd_r2")
        if r1 + r2 > 0:
            vout = vin * r2 / (r1 + r2)
            st.metric("Vout across R2", f"{vout:.6f} V")
            st.caption(f"Divider ratio R2/(R1+R2) = {r2 / (r1 + r2):.6f}")

    with tab3:
        mode = st.radio("Combination", ["Series", "Parallel"], horizontal=True)
        raw = st.text_input("Resistances (Ω), comma-separated", "100, 220, 470")
        try:
            parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
            if not parts:
                st.warning("Enter at least one value.")
            elif mode == "Series":
                req = sum(parts)
                st.metric("Equivalent R (series)", f"{req:.6f} Ω")
            else:
                req = 1.0 / sum(1.0 / x for x in parts if x > 0)
                st.metric("Equivalent R (parallel)", f"{req:.6f} Ω")
        except ValueError:
            st.error("Invalid numbers — use commas between values (e.g. 100, 220, 470).")


def page_about() -> None:
    st.subheader("About ElectroLab")
    st.markdown(
        """
        **ElectroLab** is a small **Python** project for **ECE** students and hobbyists:

        - **NumPy** — numerical arrays and FFT  
        - **SciPy** — standard waveforms (`square`, `sawtooth`)  
        - **Matplotlib** — publication-style plots with a dark theme  
        - **Streamlit** — interactive web UI without writing HTML/JS  

        Use it to visualize how harmonics appear in non-sinusoidal signals and to double-check
        passive circuit math before lab or PCB work.

        ---
        **Author:** Ishanesh Khanal · **License:** MIT (see `LICENSE` if you add one)
        """
    )


def main() -> None:
    with st.sidebar:
        st.title("⚡ ElectroLab")
        st.caption("ECE · Python toolkit")
        page = st.radio(
            "Navigate",
            ["Signals & FFT", "Circuit calculators", "About"],
            label_visibility="collapsed",
        )

    st.title("ElectroLab")
    if page == "Signals & FFT":
        page_signals()
    elif page == "Circuit calculators":
        page_circuits()
    else:
        page_about()


if __name__ == "__main__":
    main()
