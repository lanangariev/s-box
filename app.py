import io
import json
import secrets
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import core

BASE = Path(__file__).parent
DATA = BASE / "data"
RES = BASE / "results"
FIG = RES / "figures"
MAX_SIDE = 1024  # batasi ukuran supaya server gratis tidak berat

st.set_page_config(page_title="ML S-Box Image Encryption", page_icon="🔐", layout="wide")


# ------------------------------------------------------------------ helpers
@st.cache_resource
def load_boxes():
    sbox = core.load_sbox(DATA / "best_sbox.npy")
    inv = core.load_sbox(DATA / "inverse_sbox.npy")
    if not np.array_equal(inv[sbox], np.arange(256)):
        raise ValueError("Inverse S-Box tidak cocok dengan S-Box.")
    return sbox, inv


@st.cache_data
def read_csv(name):
    return pd.read_csv(RES / name)


def to_gray(file_or_path):
    img = Image.open(file_or_path).convert("L")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        st.info(f"Gambar diperkecil ke {img.size[0]}×{img.size[1]} agar proses cepat.")
    return np.array(img, dtype=np.uint8)


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def parse_hex(text, n_bytes, label):
    text = text.strip()
    try:
        b = bytes.fromhex(text)
    except ValueError:
        st.error(f"{label} harus berupa hexadecimal.")
        return None
    if len(b) != n_bytes:
        st.error(f"{label} harus {n_bytes * 2} karakter hex ({n_bytes} byte).")
        return None
    return b


def hist_fig(arrays, labels, colors):
    fig, axes = plt.subplots(1, len(arrays), figsize=(5 * len(arrays), 3))
    axes = np.atleast_1d(axes)
    ymax = max(core.histogram(a).max() for a in arrays) * 1.05
    for ax, a, lab, col in zip(axes, arrays, labels, colors):
        ax.bar(np.arange(256), core.histogram(a), width=1.0, color=col)
        ax.set_xlim(0, 255)
        ax.set_ylim(0, ymax)
        ax.set_title(lab)
        ax.set_xlabel("Intensitas piksel")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def show_fig(name, caption=None):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)


sbox, inv_sbox = load_boxes()

# ------------------------------------------------------------------ header
st.title("🔐 ML-Based S-Box untuk Image Encryption")
st.caption(
    "S-Box 8-bit hasil Simulated Annealing + Machine Learning (Firzha) · "
    "Enkripsi PSD-v1 + MBCR/UACI (Faiz) · Entropy & histogram (Bila)"
)

tab_sbox, tab_enc, tab_dec, tab_rand, tab_diff = st.tabs(
    ["1. S-Box", "2. Enkripsi", "3. Dekripsi", "4. Randomness", "5. MBCR & UACI"]
)

# ================================================================== S-BOX
with tab_sbox:
    version = json.loads((DATA / "sbox_version.json").read_text())
    m = version["metrics"]
    c = st.columns(6)
    c[0].metric("Bijective", "Ya" if version["bijective"] else "Tidak")
    c[1].metric("NL min", m["nl_min"])
    c[2].metric("SAC rata-rata", f'{m["sac_mean"]:.4f}')
    c[3].metric("BIC-NL min", m["bic_nl_min"])
    c[4].metric("DAP", f'{m["dap"]:.5f}')
    c[5].metric("LAP (bias)", f'{m["lap"]:.5f}')

    st.subheader("Tabel S-Box 16 × 16")
    hexify = st.toggle("Tampilkan dalam hex", value=True)
    grid = sbox.reshape(16, 16)
    cols = [f"{i:X}" for i in range(16)]
    df = pd.DataFrame(grid, index=cols, columns=cols)
    if hexify:
        df = df.map(lambda v: f"{v:02X}")
    st.dataframe(df, use_container_width=True)

    st.subheader("Perbandingan metrik")
    st.dataframe(read_csv("sbox_metrics.csv"), use_container_width=True, hide_index=True)

    with st.expander("Detail model & hasil ablation"):
        st.json(version["hyperparameters"], expanded=False)
        st.write("**Aturan seleksi:**", version["selection_rule"])
        st.dataframe(read_csv("ablation_results.csv"), use_container_width=True, hide_index=True)
        a, b = st.columns(2)
        with a:
            show_fig("final_sbox_comparison.png", "Perbandingan S-Box final")
            show_fig("ablation_nl.png", "Ablation NL")
        with b:
            show_fig("baseline_random_distribution.png", "Distribusi S-Box acak")
            show_fig("pilot_D_curves.png", "Kurva training")

    st.download_button("⬇️ Unduh best_sbox.npy", (DATA / "best_sbox.npy").read_bytes(), "best_sbox.npy")

# ================================================================ ENKRIPSI
with tab_enc:
    st.write("Gambar diubah ke grayscale 8-bit, lalu dienkripsi dengan "
             "**Permutation → Substitution (S-Box) → Forward Diffusion → Backward Diffusion**.")
    src = st.radio("Sumber gambar", ["Mandrill (default)", "Upload sendiri"], horizontal=True)
    up = st.file_uploader("Upload gambar", type=["png", "jpg", "jpeg", "bmp"]) if src == "Upload sendiri" else None

    key_mode = st.radio("Key", ["Buat key acak", "Masukkan key sendiri"], horizontal=True)
    key_hex = st.text_input("Key (64 karakter hex)", type="password") if key_mode == "Masukkan key sendiri" else None

    if st.button("🔒 Enkripsi", type="primary"):
        if src == "Upload sendiri" and up is None:
            st.warning("Upload gambar dulu.")
            st.stop()
        plain = to_gray(up if up else DATA / "mandrill.png")
        key = secrets.token_bytes(32) if key_hex is None else parse_hex(key_hex, 32, "Key")
        if key is None:
            st.stop()
        nonce = secrets.token_bytes(16)
        t0 = time.perf_counter()
        cipher = core.encrypt_image(plain, sbox, key, nonce)
        dt = time.perf_counter() - t0
        st.session_state.enc = dict(plain=plain, cipher=cipher, key=key, nonce=nonce, time=dt)

    if "enc" in st.session_state:
        e = st.session_state.enc
        a, b = st.columns(2)
        a.image(e["plain"], caption="Plaintext", use_container_width=True, clamp=True)
        b.image(e["cipher"], caption="Ciphertext", use_container_width=True, clamp=True)
        st.success(f"Selesai dalam {e['time']:.3f} detik · ukuran {e['plain'].shape[1]}×{e['plain'].shape[0]}")
        st.warning("Simpan key & nonce di bawah. Tanpa keduanya gambar **tidak bisa** didekripsi.")
        st.code(f"KEY   = {e['key'].hex()}\nNONCE = {e['nonce'].hex()}")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Unduh ciphertext (PNG)", png_bytes(e["cipher"]), "cipher.png", "image/png")
        d2.download_button("⬇️ Unduh plaintext (PNG)", png_bytes(e["plain"]), "plain.png", "image/png")
        st.caption("Ciphertext wajib disimpan sebagai PNG. JPEG akan merusak nilai piksel sehingga dekripsi gagal.")

# ================================================================ DEKRIPSI
with tab_dec:
    st.write("Upload ciphertext PNG lalu masukkan key dan nonce yang dipakai saat enkripsi.")
    use_last = "enc" in st.session_state and st.checkbox("Pakai hasil enkripsi terakhir di tab 2", value=True)
    if use_last:
        e = st.session_state.enc
        cipher_in, key, nonce = e["cipher"], e["key"], e["nonce"]
    else:
        cf = st.file_uploader("Ciphertext (PNG)", type=["png"], key="dec_up")
        k = st.text_input("Key (64 hex)", type="password", key="dec_key")
        n = st.text_input("Nonce (32 hex)", key="dec_nonce")
        cipher_in = np.array(Image.open(cf).convert("L"), dtype=np.uint8) if cf else None
        key = parse_hex(k, 32, "Key") if k else None
        nonce = parse_hex(n, 16, "Nonce") if n else None

    if st.button("🔓 Dekripsi", type="primary"):
        if cipher_in is None or key is None or nonce is None:
            st.warning("Lengkapi ciphertext, key, dan nonce.")
        else:
            t0 = time.perf_counter()
            dec = core.decrypt_image(cipher_in, sbox, inv_sbox, key, nonce)
            dt = time.perf_counter() - t0
            a, b = st.columns(2)
            a.image(cipher_in, caption="Ciphertext", use_container_width=True, clamp=True)
            b.image(dec, caption="Hasil dekripsi", use_container_width=True, clamp=True)
            st.success(f"Dekripsi selesai dalam {dt:.3f} detik.")
            if use_last:
                ok = np.array_equal(dec, st.session_state.enc["plain"])
                (st.success if ok else st.error)(f"Identik dengan plaintext asli: {ok}")
            st.download_button("⬇️ Unduh hasil dekripsi", png_bytes(dec), "decrypted.png", "image/png")

# ============================================================== RANDOMNESS
with tab_rand:
    if "enc" in st.session_state:
        plain, cipher = st.session_state.enc["plain"], st.session_state.enc["cipher"]
        st.caption("Dihitung dari hasil enkripsi terakhir di tab 2.")
        rows = []
        for label, img in [("Plaintext", plain), ("Ciphertext", cipher)]:
            chi, p, crit = core.chi_square(img)
            rows.append({"Gambar": label, "Entropy (bit/piksel)": core.entropy(img),
                         "Selisih dari 8": 8 - core.entropy(img), "Chi-square": chi,
                         "Nilai kritis (α=0.05)": crit, "p-value": p,
                         "Seragam?": "Ya" if p > 0.05 else "Tidak"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.pyplot(hist_fig([plain, cipher], ["Histogram plaintext", "Histogram ciphertext"],
                           ["tab:blue", "tab:red"]))
    else:
        st.info("Belum ada enkripsi di sesi ini. Ditampilkan hasil eksperimen Mandrill (Bila).")
        st.dataframe(read_csv("entropy_results.csv"), use_container_width=True, hide_index=True)
        st.dataframe(read_csv("chi_square_results.csv"), use_container_width=True, hide_index=True)
        a, b = st.columns(2)
        with a:
            show_fig("histogram_original.png", "Histogram original")
        with b:
            show_fig("histogram_cipher.png", "Histogram ciphertext")

# ============================================================ MBCR & UACI
with tab_diff:
    st.write("Uji diferensial: ubah **1 bit** pada satu piksel plaintext, enkripsi lagi dengan key & nonce yang sama, "
             "lalu bandingkan dua ciphertext. Ideal: MBCR ≈ 50%, UACI ≈ 33,46%.")
    st.subheader("Hasil eksperimen (10 trial)")
    st.dataframe(read_csv("mbcr_uaci_summary.csv"), use_container_width=True, hide_index=True)
    with st.expander("Detail per trial & grafik"):
        cols = ["trial", "position", "pixel_y", "pixel_x", "original_pixel", "modified_pixel",
                "MBCR_percent", "UACI_percent"]
        st.dataframe(read_csv("mbcr_uaci_results.csv")[cols], use_container_width=True, hide_index=True)
        a, b = st.columns(2)
        with a:
            show_fig("mbcr_graph.png")
        with b:
            show_fig("uaci_graph.png")

    st.subheader("Coba sendiri")
    plain = st.session_state.enc["plain"] if "enc" in st.session_state else to_gray(DATA / "mandrill.png")
    h, w = plain.shape
    c1, c2, c3 = st.columns(3)
    y = c1.number_input("Baris piksel (y)", 0, h - 1, 0)
    x = c2.number_input("Kolom piksel (x)", 0, w - 1, 0)
    bit = c3.number_input("Bit yang dibalik (0 = LSB)", 0, 7, 0)
    if st.button("▶️ Jalankan uji"):
        key, nonce = secrets.token_bytes(32), secrets.token_bytes(16)
        p2 = plain.copy()
        p2[y, x] ^= np.uint8(1 << bit)
        C1 = core.encrypt_image(plain, sbox, key, nonce)
        C2 = core.encrypt_image(p2, sbox, key, nonce)
        m1, m2, m3 = st.columns(3)
        m1.metric("MBCR", f"{core.mbcr(C1, C2):.4f}%", f"{core.mbcr(C1, C2) - 50:+.4f} dari 50%")
        m2.metric("UACI", f"{core.uaci(C1, C2):.4f}%", f"{core.uaci(C1, C2) - 33.46:+.4f} dari 33,46%")
        m3.metric("NPCR", f"{core.npcr(C1, C2):.4f}%")
        diff = (C1 != C2).astype(np.uint8) * 255
        a, b, c = st.columns(3)
        a.image(C1, caption="C1", use_container_width=True, clamp=True)
        b.image(C2, caption="C2 (1 bit plaintext diubah)", use_container_width=True, clamp=True)
        c.image(diff, caption="Piksel yang berbeda (putih)", use_container_width=True, clamp=True)

st.divider()
st.caption("Catatan: metrik yang baik tidak otomatis membuktikan sistem aman. Aplikasi ini untuk keperluan tugas kuliah.")
