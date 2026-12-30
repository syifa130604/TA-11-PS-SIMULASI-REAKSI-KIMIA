import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.integrate import solve_ivp

st.set_page_config(page_title="Simulasi Stiff ODE Robertson", layout="wide")
# ---- tampilan: rumus melayang dan animasi loading ----
rumus = ["y' = f(t, y)", "J = ∂f/∂y", "h < 2/|λ|", "yₙ₊₁ = yₙ + h·f(yₙ)",
         "yₙ₊₁ = yₙ + h·f(yₙ₊₁)", "e^(λt)", "y₁ + y₂ + y₃ = 1", "k₃ = 3·10⁷",
         "|1 + hλ| < 1", "dy₃/dt = k₃y₂²"]
melayang = "".join(
    f'<span style="left:{(i*37) % 92 + 2}%;animation-duration:{18 + i % 5*4}s;'
    f'animation-delay:-{i*3.7}s">{r}</span>' for i, r in enumerate(rumus))
st.markdown("""<style>
.rumus{position:fixed;inset:0;pointer-events:none;overflow:hidden;z-index:0}
.rumus span{position:absolute;top:100%;white-space:nowrap;font:italic 17px Georgia,serif;
  color:#38b2ac;opacity:.28;animation:naik linear infinite}
@keyframes naik{to{transform:translateY(-110vh) rotate(8deg)}}
.judul{padding:22px 26px;border-radius:14px;border:1px solid #38b2ac66;
  background:linear-gradient(120deg,#0f3d4c,#1f6f6a,#0f3d4c);background-size:200% 100%;
  animation:geser 9s ease infinite;color:#fff;margin-bottom:12px}
.judul h1{color:#fff;margin:0;padding:0;font-size:2rem}
.judul p{margin:6px 0 0}
@keyframes geser{50%{background-position:100% 0}}
.muat{position:fixed;inset:0;z-index:999999;display:flex;flex-direction:column;
  align-items:center;justify-content:center;background:#0b1620e6;color:#fff}
.cincin{width:76px;height:76px;border-radius:50%;border:6px solid #ffffff22;
  border-top-color:#4fd1c5;animation:putar .9s linear infinite}
.muat b{margin-top:18px;font-size:1.15rem}
.muat i{margin-top:8px;color:#4fd1c5;animation:denyut 1s ease-in-out infinite alternate}
@keyframes putar{to{transform:rotate(360deg)}}
@keyframes denyut{from{opacity:.3}}
@media (prefers-reduced-motion:reduce){.rumus{display:none}.judul,.cincin,.muat i{animation:none}}
</style>""" + f'<div class="rumus">{melayang}</div>', unsafe_allow_html=True)
st.markdown('<div class="judul"><h1>Simulasi reaksi kimia Robertson</h1>'
            '<p>Bandingkan metode eksplisit dengan solver untuk sistem kaku. '
            'Ubah pengaturan, lalu lihat kapan Euler meledak.</p></div>', unsafe_allow_html=True)
loading = st.empty()
loading.markdown('<div class="muat"><div class="cincin"></div><b>Sedang menjalankan analisis</b>'
                 "<i>menyelesaikan y' = f(t, y) ...</i></div>", unsafe_allow_html=True)
awal_muat = time.perf_counter()
plt.rcParams.update({"savefig.transparent": True, "text.color": "#8a97a8",
                     "axes.labelcolor": "#8a97a8", "axes.edgecolor": "#8a97a8",
                     "xtick.color": "#8a97a8", "ytick.color": "#8a97a8",
                     "legend.framealpha": 0})
st.latex(r"""\begin{aligned}
y_1' &= -0.04y_1 + 10^4 y_2y_3\\
y_2' &= 0.04y_1 - 10^4 y_2y_3 - k_3 y_2^2\\
y_3' &= k_3 y_2^2 \end{aligned}""")

with st.sidebar:
    st.header("Pengaturan")
    k3 = st.select_slider("Konstanta laju k3", [1e5, 1e6, 1e7, 3e7, 1e8], value=3e7,
                          format_func=lambda v: f"{v:.0e}")
    h = st.select_slider("Ukuran langkah Euler (h)", [0.0001, 0.0005, 0.001, 0.005, 0.01], value=0.01)
    t_end = st.slider("Waktu akhir", 1, 40, 40)
    metode = st.selectbox("Stiff solver untuk grafik", ["Radau", "BDF", "LSODA"])

def model(t, y):
    y1, y2, y3 = y
    a = -0.04*y1 + 1e4*y2*y3
    c = k3*y2**2
    return np.array([a, -a - c, c])

def euler(y0, t_end, h):
    n = int(round(t_end/h))
    t = np.linspace(0, t_end, n+1)
    y = np.zeros((n+1, 3))
    y[0] = y0
    for i in range(n):
        y[i+1] = y[i] + h*model(t[i], y[i])
        if not np.all(np.isfinite(y[i+1])) or np.abs(y[i+1]).max() > 1e10:
            return t[:i+2], y[:i+2], False
    return t, y, True

def rk4(y0, t_end, h):
    n = int(round(t_end/h))
    t = np.linspace(0, t_end, n+1)
    y = np.zeros((n+1, 3))
    y[0] = y0
    for i in range(n):
        a = model(t[i], y[i])
        b = model(t[i] + h/2, y[i] + h/2*a)
        c = model(t[i] + h/2, y[i] + h/2*b)
        d = model(t[i] + h, y[i] + h*c)
        y[i+1] = y[i] + h/6*(a + 2*b + 2*c + d)
        if not np.all(np.isfinite(y[i+1])) or np.abs(y[i+1]).max() > 1e10:
            return t[:i+2], y[:i+2], False
    return t, y, True

def jacobian(y):
    _, y2, y3 = y
    return np.array([[-0.04, 1e4*y3, 1e4*y2],
                     [0.04, -1e4*y3 - 2*k3*y2, -1e4*y2],
                     [0, 2*k3*y2, 0]])

y0 = [1.0, 0.0, 0.0]
ref = solve_ivp(model, (0, t_end), y0, method="Radau", rtol=1e-11, atol=1e-14).y[:, -1]
def galat(y):
    return np.max(np.abs((y - ref)/ref))

baris, manual = [], {}
for nama, fungsi in [("Euler", euler), ("RK4", rk4)]:
    mulai = time.perf_counter()
    t, y, ok = fungsi(y0, t_end, h)
    durasi = time.perf_counter() - mulai
    manual[nama] = (t, y, ok)
    nfev = (len(t)-1) * (1 if nama == "Euler" else 4)
    baris.append([nama, durasi, nfev, len(t)-1, f"{galat(y[-1]):.1e}" if ok else "-",
                  "Berhasil" if ok else "Gagal"])

sol = {}
for m in ["RK45", "Radau", "BDF", "LSODA"]:
    mulai = time.perf_counter()
    s = solve_ivp(model, (0, t_end), y0, method=m, rtol=1e-6, atol=1e-10)
    baris.append([m, time.perf_counter()-mulai, s.nfev, len(s.t)-1, f"{galat(s.y[:, -1]):.1e}",
                  "Berhasil" if s.success else "Gagal"])
    sol[m] = s

tab1, tab2, tab3, tab4 = st.tabs(["Kegagalan eksplisit", "Kinerja solver",
                                  "Analisis kekakuan", "Jangka panjang"])

with tab1:
    for nama, (t, y, ok) in manual.items():
        if ok:
            st.success(f"{nama} dengan h = {h} stabil sampai t = {t_end}.")
        else:
            st.error(f"{nama} dengan h = {h} meledak di t = {t[-1]:.3f}.")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, (nama, (t, y, ok)) in zip(ax, manual.items()):
        a.plot(t, y[:, 1], "r", label=nama)
        a.plot(sol[metode].t, sol[metode].y[1], "g--", label=metode)
        if not ok:
            a.set_yscale("symlog", linthresh=1e-5)
        a.set(title=f"{nama} dan {metode}", xlabel="t", ylabel="y2")
        a.legend()
    fig.tight_layout()
    st.pyplot(fig)
    st.write("Metode eksplisit hanya stabil jika h kali nilai eigen berada di dalam daerah "
             "stabilitasnya. Di sumbu real, batasnya h < 2/|λ| untuk Euler dan "
             "h < 2,785/|λ| untuk RK4.")

with tab2:
    df = pd.DataFrame(baris, columns=["Metode", "Waktu (detik)", "nfev", "Jumlah langkah",
                                      "Error relatif", "Status"])
    st.dataframe(df, hide_index=True)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(df["Metode"], df["nfev"], color="#2f6f6a")
    ax.set_yscale("log")
    ax.set_ylabel("nfev (skala log)")
    st.pyplot(fig)
    st.write("Radau dan BDF bersifat implisit: tiap langkah diselesaikan dengan iterasi Newton "
             "yang memakai matriks Jacobian. Biaya per langkahnya lebih besar, tetapi langkahnya "
             "tidak dibatasi stabilitas sehingga jumlah langkahnya jauh lebih sedikit.")

with tab3:
    ts = sol["Radau"].t[1:]
    eig = np.array([np.sort(np.abs(np.linalg.eigvals(jacobian(v)).real))
                    for v in sol["Radau"].y.T[1:]])
    lam_max, lam_min = eig[:, 2], eig[:, 1]
    st.metric("Rasio kekakuan di waktu akhir", f"{lam_max[-1]/lam_min[-1]:.1e}")
    st.metric("Batas h Euler di waktu akhir", f"{2/lam_max[-1]:.1e}")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.loglog(ts, lam_max, label="|λ| tercepat")
    ax.loglog(ts, lam_min, label="|λ| terlambat (bukan nol)")
    ax.set(xlabel="t", ylabel="|Re λ|")
    ax.legend()
    st.pyplot(fig)
    st.write("Satu nilai eigen selalu nol karena y1 + y2 + y3 tetap 1, jadi tidak dihitung.")

with tab4:
    s = solve_ivp(model, (0, 1e11), y0, method="BDF", rtol=1e-6, atol=1e-10,
                  t_eval=np.logspace(-5, 11, 400))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.semilogx(s.t, s.y[0], label="y1")
    ax.semilogx(s.t, s.y[1]*1e4, label="y2 x 10^4")
    ax.semilogx(s.t, s.y[2], label="y3")
    ax.set(xlabel="t (skala log)", ylabel="konsentrasi")
    ax.legend()
    st.pyplot(fig)

# loading tampil minimal 1,2 detik agar terlihat (tidak memengaruhi waktu di tabel)
time.sleep(max(0, 1.2 - (time.perf_counter() - awal_muat)))
loading.empty()
