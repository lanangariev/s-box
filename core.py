"""Inti algoritma PSD-v1 (Permutation-Substitution-Bidirectional-Diffusion).

Disalin dari notebook Faiz (encryption.ipynb / decryption.ipynb) dan Bila
(randomness.ipynb) tanpa mengubah logika, supaya hasil di web sama dengan
hasil di Colab.
"""
import hashlib
import hmac

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- S-Box
def load_sbox(path):
    data = np.load(path, allow_pickle=False).reshape(-1)
    if data.size != 256:
        raise ValueError("S-Box harus memiliki 256 elemen.")
    if data.dtype.kind not in "iu":
        raise ValueError("S-Box harus bertipe integer.")
    if np.any(data < 0) or np.any(data > 255):
        raise ValueError("Nilai S-Box harus 0-255.")
    if np.unique(data).size != 256:
        raise ValueError("S-Box tidak bijektif.")
    return data.astype(np.uint8)


# ------------------------------------------------------- Key schedule
def derive_bytes(key, nonce, label, length):
    material = hmac.new(key, b"PSD-v1|" + label + b"|" + nonce, hashlib.sha256).digest()
    return hashlib.shake_256(material).digest(length)


def generate_parameters(n, key, nonce):
    seed = int.from_bytes(derive_bytes(key, nonce, b"permutation", 16), byteorder="big")
    rng = np.random.Generator(np.random.PCG64(seed))
    permutation = rng.permutation(n)
    mask_f = np.frombuffer(derive_bytes(key, nonce, b"forward", n + 1), dtype=np.uint8)
    mask_b = np.frombuffer(derive_bytes(key, nonce, b"backward", n + 1), dtype=np.uint8)
    return permutation, mask_f, mask_b


# ---------------------------------------------------------- Diffusion
def diffusion(data, sbox, mask, reverse=False):
    d, s, m = data.tolist(), sbox.tolist(), mask.tolist()
    n = len(d)
    out = [0] * n
    prev = m[-1]
    for i in (range(n - 1, -1, -1) if reverse else range(n)):
        v = s[(d[i] + prev) % 256] ^ m[i]
        out[i] = v
        prev = v
    return np.array(out, dtype=np.uint8)


def inverse_diffusion(data, inverse_sbox, mask, reverse=False):
    c, inv, m = data.tolist(), inverse_sbox.tolist(), mask.tolist()
    n = len(c)
    out = [0] * n
    prev = m[-1]
    for i in (range(n - 1, -1, -1) if reverse else range(n)):
        out[i] = (inv[c[i] ^ m[i]] - prev) % 256
        prev = c[i]
    return np.array(out, dtype=np.uint8)


# ------------------------------------------------ Encrypt / Decrypt
def encrypt_image(image, sbox, key, nonce):
    shape = image.shape
    flat = np.asarray(image, dtype=np.uint8).flatten()
    perm, mask_f, mask_b = generate_parameters(len(flat), key, nonce)
    x = sbox[flat[perm]]
    x = diffusion(x, sbox, mask_f, reverse=False)
    x = diffusion(x, sbox, mask_b, reverse=True)
    return x.reshape(shape)


def decrypt_image(cipher, sbox, inverse_sbox, key, nonce):
    shape = cipher.shape
    flat = np.asarray(cipher, dtype=np.uint8).flatten()
    perm, mask_f, mask_b = generate_parameters(len(flat), key, nonce)
    x = inverse_diffusion(flat, inverse_sbox, mask_b, reverse=True)
    x = inverse_diffusion(x, inverse_sbox, mask_f, reverse=False)
    x = inverse_sbox[x]
    out = np.empty_like(x)
    out[perm] = x
    return out.reshape(shape)


# ------------------------------------------------------- Randomness
def histogram(image):
    return np.bincount(image.flatten(), minlength=256)


def entropy(image):
    p = histogram(image) / image.size
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def chi_square(image, alpha=0.05):
    h = histogram(image)
    expected = image.size / 256
    chi = float(np.sum((h - expected) ** 2 / expected))
    p_value = float(stats.chi2.sf(chi, 255))
    critical = float(stats.chi2.ppf(1 - alpha, 255))
    return chi, p_value, critical


# ------------------------------------------------------ Differential
def mbcr(c1, c2):
    """Persentase bit ciphertext yang berubah."""
    diff_bits = np.unpackbits(np.bitwise_xor(c1, c2)).sum()
    return 100.0 * diff_bits / (c1.size * 8)


def uaci(c1, c2):
    diff = np.abs(c1.astype(np.int16) - c2.astype(np.int16))
    return 100.0 * diff.sum() / (255.0 * c1.size)


def npcr(c1, c2):
    return 100.0 * np.count_nonzero(c1 != c2) / c1.size
