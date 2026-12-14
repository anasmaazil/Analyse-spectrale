"""
Analyse spectrale et échantillonnage (TD-02 - DSP / TNS)
========================================================
Version améliorée et lisible combinant :
  1. Spectres exacts (original, échantillonné unilatéral/bilatéral, filtré LPFi)
  2. Diagnostic d'aliasing + équations exactes de x(t) et y(t) reconstruit
  
  3. Mise en évidence visuelle des raies altérées par aliasing (en rouge)
  4. Comparaison temporelle : signal analogique x(t), échantillons x[n] et y(t)
  5. Vérification numérique par FFT superposée aux raies théoriques
"""

import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ==============================================================================
# 1. MOTEUR D'ANALYSE SPECTRALE EXACTE (SOMME DE COSINUS + COMPOSANTE DC)
# ==============================================================================

def spectre_bilateral_original(dc=0.0, composantes=None):
    """
    Calcule le spectre bilatéral exact d'un signal analogique :
        x(t) = dc + somme( A_i * cos(2*pi*f_i*t + phi_i) )

    Paramètres :
        dc          : amplitude de la composante continue (f = 0 Hz)
        composantes : liste de tuples (A, f) ou (A, f, phi_rad)
    Retourne :
        dict {frequence_Hz: amplitude_complexe}
    """
    spectre = defaultdict(complex)
    if dc != 0:
        spectre[0.0] += dc

    for comp in (composantes or []):
        A, f = comp[0], comp[1]
        phi = comp[2] if len(comp) == 3 else 0.0

        if f == 0:
            spectre[0.0] += A * np.cos(phi)
        else:
            spectre[round(f, 6)] += (A / 2.0) * np.exp(1j * phi)
            spectre[round(-f, 6)] += (A / 2.0) * np.exp(-1j * phi)

    return {f: a for f, a in spectre.items() if abs(a) > 1e-12}


def spectre_bilateral_echantillonne(spectre_orig, fs, f_max):
    """
    Calcule le spectre bilatéral normalisé du signal échantillonné sur [-f_max, +f_max]
    par périodisation de période fs :
        X_s(f) = somme_k X(f - k*fs)
    Les composantes qui se chevauchent (aliasing) sont automatiquement sommées.
    """
    spectre_ech = defaultdict(complex)
    f_sig_max = max((abs(f) for f in spectre_orig), default=0.0)
    k_max = int(np.ceil((f_max + f_sig_max) / fs)) + 1

    for k in range(-k_max, k_max + 1):
        for f_orig, amp in spectre_orig.items():
            f_rep = round(f_orig + k * fs, 6)
            if -f_max <= f_rep <= f_max:
                spectre_ech[f_rep] += amp

    return {f: a for f, a in spectre_ech.items() if abs(a) > 1e-12}


def convertir_en_unilateral(spectre_bilateral):
    """
    Convertit un spectre bilatéral d'un signal réel en spectre unilatéral (f >= 0).
    Pour f = 0 : |X(0)| inchangé. Pour f > 0 : 2 * |X(f)|.
    """
    unilateral = {}
    for f, amp in spectre_bilateral.items():
        if f == 0:
            unilateral[0.0] = abs(amp)
        elif f > 0:
            unilateral[f] = 2.0 * abs(amp)
    return unilateral


def filtre_passe_bas_ideal(spectre_bilateral, fc, inclure_bord=True):
    """Applique un filtre passe-bas idéal (LPFi) de fréquence de coupure fc (Hz)."""
    if inclure_bord:
        return {f: a for f, a in spectre_bilateral.items() if abs(f) <= fc}
    return {f: a for f, a in spectre_bilateral.items() if abs(f) < fc}


def frequence_repliee(f, fs):
    """Calcule la fréquence apparente dans [0, fs/2] d'une composante de fréquence f."""
    return abs(f - np.floor(f / fs + 0.5) * fs)


def detecter_aliasing(composantes, fs):
    """Affiche un diagnostic d'aliasing selon le critère de Nyquist-Shannon (f < fs/2)."""
    f_nyquist = fs / 2.0
    print(f"--- Diagnostic d'aliasing (fs = {fs:g} Hz, Nyquist = {f_nyquist:g} Hz) ---")
    aliasing_trouve = False

    for comp in composantes:
        f = comp[1]
        if f > f_nyquist:
            aliasing_trouve = True
            f_alias = frequence_repliee(f, fs)
            print(f"  [ALIASING]       f = {f:g} Hz (> {f_nyquist:g} Hz) -> se replie sur {f_alias:g} Hz")
        elif f == f_nyquist:
            print(f"  [LIMITE NYQUIST] f = {f:g} Hz (= fs/2) -> chevauchement exact de +fs/2 et -fs/2")
        else:
            print(f"  [OK]             f = {f:g} Hz (< {f_nyquist:g} Hz)")

    if not aliasing_trouve:
        print("  Aucun repliement strict (f > fs/2) détecté.")


def expression_signal(spectre_bilateral):
    """Formate l'équation temporelle x(t) = A0 + somme(Ak * cos(2*pi*fk*t + phik))."""
    termes = []
    for f in sorted(spectre_bilateral):
        a = spectre_bilateral[f]
        if f == 0:
            if abs(a) > 1e-12:
                termes.append(f"{a.real:g}")
        elif f > 0:
            A = 2.0 * abs(a)
            phi = np.angle(a)
            ph_str = "" if abs(phi) < 1e-9 else f"{phi / np.pi:+.3g}π"
            termes.append(f"{A:g}·cos(2π·{f:g}·t{ph_str})")
    return " + ".join(termes) if termes else "0"


def spectres_identiques(spec_a, spec_b, tol=1e-9):
    """Vérifie si deux spectres de raies sont identiques (fréquences et amplitudes)."""
    if set(spec_a) != set(spec_b):
        return False
    return all(abs(spec_a[f] - spec_b[f]) < tol for f in spec_a)


def synthetiser_signal(spectre_bilateral, t):
    """Reconstruit le signal temporel réel à partir de son spectre bilatéral."""
    y = np.zeros_like(t, dtype=complex)
    for f, amp in spectre_bilateral.items():
        y += amp * np.exp(2j * np.pi * f * t)
    return y.real


def afficher_table_spectre(spectre, titre, unilateral=False):
    """Affiche en console les fréquences et amplitudes d'un spectre."""
    print(f"  {titre}")
    symbole = "A" if unilateral else "|X(f)|"
    for f in sorted(spectre):
        amp = abs(spectre[f])
        print(f"    f = {f / 1000:7.2f} kHz  |  {symbole} = {amp:g}")


# ==============================================================================
# 2. FONCTIONS DE TRACÉ (FRÉQUENTIEL & TEMPOREL)
# ==============================================================================

def tracer_spectre(ax, spectre, titre, f_min, f_max, couleur="tab:blue",
                   fc_filtre=None, spec_reference=None):
    """
    Trace un spectre de raies (amplitude en fonction de la fréquence en kHz).
    Si spec_reference est fourni, les raies modifiées ou parasites (aliasing)
    sont automatiquement mises en évidence en rouge.
    """
    freqs = sorted(spectre)
    amps = [abs(spectre[f]) for f in freqs]

    if freqs:
        if spec_reference is not None:
            # Sépare les raies conformes à l'original des raies altérées par aliasing
            f_ok, a_ok, f_err, a_err = [], [], [], []
            for f in freqs:
                amp = abs(spectre[f])
                ref = spec_reference.get(f, 0.0)
                if abs(spectre[f] - ref) < 1e-9:
                    f_ok.append(f / 1000.0)
                    a_ok.append(amp)
                else:
                    f_err.append(f / 1000.0)
                    a_err.append(amp)

            if f_ok:
                ml, sl, _ = ax.stem(f_ok, a_ok, basefmt=" ", label="Raies fidèles")
                plt.setp(sl, color=couleur, linewidth=1.8)
                plt.setp(ml, color=couleur, markersize=5)
            if f_err:
                ml, sl, _ = ax.stem(f_err, a_err, basefmt=" ", label="Raies altérées / aliasing")
                plt.setp(sl, color="crimson", linewidth=2.2)
                plt.setp(ml, color="crimson", markersize=6)
        else:
            freqs_khz = [f / 1000.0 for f in freqs]
            ml, sl, _ = ax.stem(freqs_khz, amps, basefmt=" ")
            plt.setp(sl, color=couleur, linewidth=1.8)
            plt.setp(ml, color=couleur, markersize=5)

        y_offset = max(amps) * 0.04
        for f, a in zip(freqs, amps):
            ax.text(f / 1000.0, a + y_offset, f"{a:.3g}", ha="center", va="bottom", fontsize=8)

    if fc_filtre is not None:
        fc_khz = fc_filtre / 1000.0
        x_left = -fc_khz if f_min < 0 else 0
        ax.axvspan(x_left, fc_khz, color="tab:green", alpha=0.12, label=f"LPFi (fc = {fc_khz:g} kHz)")
        ax.axvline(fc_khz, color="tab:green", linestyle="--", linewidth=1.2)
        if f_min < 0:
            ax.axvline(-fc_khz, color="tab:green", linestyle="--", linewidth=1.2)

    if fc_filtre is not None or spec_reference is not None:
        ax.legend(loc="upper right", fontsize=8)

    ax.set_title(titre, fontsize=10, fontweight="bold")
    ax.set_xlabel("Fréquence (kHz)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(f_min / 1000.0, f_max / 1000.0)
    ax.set_ylim(0, (max(amps) * 1.32) if amps else 1.0)
    ax.grid(True, linestyle=":", alpha=0.7)


def tracer_comparaison_temporelle(ax, spec_orig, spec_rec, fs, composantes):
    """Compare dans le domaine temporel x(t) analogique, x[n] échantillonné et y(t) reconstruit."""
    # Fenêtre temporelle adaptée à la plus petite fréquence non nulle (~2 à 3 périodes)
    f_non_nulles = [c[1] for c in composantes if c[1] > 0]
    f_min_sig = min(f_non_nulles) if f_non_nulles else fs / 4.0
    duree = min(max(2.5 / f_min_sig, 8.0 / fs), 0.01)

    t_c = np.linspace(0, duree, 2000)
    t_s = np.arange(0, duree + 1e-12, 1.0 / fs)

    x_orig = synthetiser_signal(spec_orig, t_c)
    x_ech = synthetiser_signal(spec_orig, t_s)

    ax.plot(t_c * 1000, x_orig, color="tab:blue", linewidth=1.6, label="Analogique original x(t)")
    ax.plot(t_s * 1000, x_ech, "ko", markersize=4.5, label=f"Échantillons x[n] (fs = {fs/1000:g} kHz)")

    if spec_rec is not None:
        y_rec = synthetiser_signal(spec_rec, t_c)
        ok = spectres_identiques(spec_rec, spec_orig)
        couleur_rec = "tab:green" if ok else "crimson"
        etat = "y(t) = x(t)" if ok else "y(t) ≠ x(t) (aliasing)"
        ax.plot(t_c * 1000, y_rec, color=couleur_rec, linestyle="--", linewidth=1.8,
                label=f"Reconstruit LPFi : {etat}")

    ax.set_title("Comparaison dans le domaine temporel", fontsize=10, fontweight="bold")
    ax.set_xlabel("Temps (ms)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper right", fontsize=8)


def analyser_exercice(nom, dc, composantes, fs, f_max, fc=None,
                      afficher_unilateral=True, afficher_temporel=True,
                      sauver_dossier=None):
    """Lance l'analyse complète (console + figures) pour un signal donné."""
    print(f"\n==================== {nom} ====================")
    detecter_aliasing(composantes, fs)

    spec_orig = spectre_bilateral_original(dc, composantes)
    spec_ech_bilat = spectre_bilateral_echantillonne(spec_orig, fs, f_max)
    spec_ech_unilat = convertir_en_unilateral(spec_ech_bilat)
    spec_rec = filtre_passe_bas_ideal(spec_ech_bilat, fc) if fc is not None else None

    print(f"  Signal original    : x(t) = {expression_signal(spec_orig)}")
    afficher_table_spectre(spec_orig, "Spectre bilatéral original :")

    if spec_rec is not None:
        print(f"  Signal reconstruit : y(t) = {expression_signal(spec_rec)}")
        ok = spectres_identiques(spec_rec, spec_orig)
        verdict = "PARFAITE : y(t) = x(t)" if ok else "ALTÉRÉE : y(t) ≠ x(t) (repliement spectral)"
        print(f"  => Reconstruction (LPFi fc = {fc/1000:g} kHz) : {verdict}")

    # Mise en page compacte : si fc est défini, original et reconstruit sont côte à côte
    nb_lignes = 2 + int(afficher_unilateral) + int(afficher_temporel)
    fig = plt.figure(figsize=(12, 2.75 * nb_lignes), constrained_layout=True)
    gs = GridSpec(nb_lignes, 2, figure=fig)
    fig.suptitle(f"{nom}  (fs = {fs/1000:g} kHz)", fontsize=13, fontweight="bold")

    f_orig_lim = max([abs(f) for f in spec_orig] + [fc or 0.0, fs / 2.0]) * 1.25

    # Ligne 0 : Spectre original (et spectre reconstruit côte à côte si LPFi actif)
    if spec_rec is not None:
        ax_orig = fig.add_subplot(gs[0, 0])
        ax_rec = fig.add_subplot(gs[0, 1])
        tracer_spectre(ax_orig, spec_orig, "1. Spectre bilatéral original", -f_orig_lim, f_orig_lim, "tab:blue")
        tracer_spectre(
            ax_rec, spec_rec,
            f"2. Spectre reconstruit après LPFi (fc = {fc/1000:g} kHz)",
            -f_orig_lim, f_orig_lim, "tab:green",
            fc_filtre=fc, spec_reference=spec_orig,
        )
    else:
        ax_orig = fig.add_subplot(gs[0, :])
        tracer_spectre(ax_orig, spec_orig, "1. Spectre bilatéral original", -f_orig_lim, f_orig_lim, "tab:blue")

    ligne = 1
    num = 3 if spec_rec is not None else 2

    # Spectre échantillonné unilatéral
    if afficher_unilateral:
        ax_uni = fig.add_subplot(gs[ligne, :])
        tracer_spectre(
            ax_uni, spec_ech_unilat,
            f"{num}. Spectre unilatéral du signal échantillonné (0 à {f_max/1000:g} kHz)",
            0, f_max, "tab:orange", fc_filtre=fc,
        )
        ligne += 1
        num += 1

    # Spectre échantillonné bilatéral
    ax_bilat = fig.add_subplot(gs[ligne, :])
    tracer_spectre(
        ax_bilat, spec_ech_bilat,
        f"{num}. Spectre bilatéral du signal échantillonné (-{f_max/1000:g} à +{f_max/1000:g} kHz)",
        -f_max, f_max, "tab:red", fc_filtre=fc,
    )
    ligne += 1

    # Comparaison temporelle x(t) vs x[n] vs y(t)
    if afficher_temporel:
        ax_t = fig.add_subplot(gs[ligne, :])
        tracer_comparaison_temporelle(ax_t, spec_orig, spec_rec, fs, composantes)

    if sauver_dossier:
        os.makedirs(sauver_dossier, exist_ok=True)
        fichier = os.path.join(sauver_dossier, f"{nom.replace(' ', '_')}.png")
        fig.savefig(fichier, dpi=140)
        print(f"  [Figure enregistrée : {fichier}]")

    plt.show()


# ==============================================================================
# 3. VÉRIFICATION NUMÉRIQUE PAR FFT (SUPERPOSÉE AUX RAIES THÉORIQUES)
# ==============================================================================

def verifier_par_fft(nom, dc, composantes, fs, N=1024, sauver_dossier=None):
    """
    Calcule la FFT numérique de x[n] = x(n/fs) sur [-fs/2, +fs/2)
    et la superpose aux raies théoriques exactes pour vérifier la concordance.
    """
    n = np.arange(N)
    t = n / fs
    x = np.full_like(t, float(dc), dtype=float)
    for comp in composantes:
        A, f = comp[0], comp[1]
        phi = comp[2] if len(comp) == 3 else 0.0
        x += A * np.cos(2 * np.pi * f * t + phi)

    X = np.fft.fftshift(np.fft.fft(x)) / N
    freqs = np.fft.fftshift(np.fft.fftfreq(N, d=1.0 / fs))

    # Spectre théorique sur la bande de Nyquist [-fs/2, +fs/2]
    spec_orig = spectre_bilateral_original(dc, composantes)
    theorie = spectre_bilateral_echantillonne(spec_orig, fs, fs / 2.0)

    ecart_max = max(
        abs(abs(X[i]) - abs(theorie.get(round(float(f), 6), 0.0)))
        for i, f in enumerate(freqs)
    )
    print(f"\n[FFT] {nom} : N = {N}, résolution Δf = {fs/N:.2f} Hz, écart max FFT/théorie = {ecart_max:.2e}")

    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    ax.plot(freqs / 1000.0, np.abs(X), color="tab:purple", linewidth=1.6, label="FFT numérique")

    f_th = sorted(theorie)
    ax.stem(
        [f / 1000.0 for f in f_th],
        [abs(theorie[f]) for f in f_th],
        linefmt="k:", markerfmt="ko", basefmt=" ",
        label="Raies théoriques exactes",
    )

    ax.set_title(f"Vérification FFT vs Théorie — {nom} (fs = {fs/1000:g} kHz, N = {N})",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Fréquence (kHz)")
    ax.set_ylabel("Amplitude |X(f)|")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(fontsize=8)

    if sauver_dossier:
        os.makedirs(sauver_dossier, exist_ok=True)
        fig.savefig(os.path.join(sauver_dossier, f"FFT_{nom.replace(' ', '_')}.png"), dpi=140)

    plt.show()


# ==============================================================================
# 4. EXERCICES DU TD-02 PRÉ-CONFIGURÉS
# ==============================================================================

if __name__ == "__main__":
    # Passez un nom de dossier (ex: "figures_td02") pour sauvegarder les graphes en PNG
    DOSSIER_EXPORT = None

    # Exercice 1 : x(t) = 5*cos(2*pi*1000*t), fs = 8 kHz, jusqu'à 20 kHz
    analyser_exercice(
        nom="Exercice 1",
        dc=0.0,
        composantes=[(5, 1000)],
        fs=8000,
        f_max=20000,
        fc=None,
        sauver_dossier=DOSSIER_EXPORT,
    )

    # Exercice 2 : x(t) = 5*cos(2*pi*2000*t) + 3*cos(2*pi*3000*t), fs = 8 kHz, LPFi fc = 4 kHz
    analyser_exercice(
        nom="Exercice 2",
        dc=0.0,
        composantes=[(5, 2000), (3, 3000)],
        fs=8000,
        f_max=20000,
        fc=4000,
        sauver_dossier=DOSSIER_EXPORT,
    )

    # Exercice 3 : x(t) = 5*cos(2*pi*2000*t) + cos(2*pi*5000*t), fs = 8 kHz, LPFi fc = 4 kHz
    analyser_exercice(
        nom="Exercice 3",
        dc=0.0,
        composantes=[(5, 2000), (1, 5000)],
        fs=8000,
        f_max=20000,
        fc=4000,
        sauver_dossier=DOSSIER_EXPORT,
    )

    # Exercice 4 : x(t) = 1 + cos(2*pi*2000*t) + 2*cos(2*pi*4000*t) + 3*cos(2*pi*6000*t), fs = 8 kHz
    analyser_exercice(
        nom="Exercice 4",
        dc=1.0,
        composantes=[(1, 2000), (2, 4000), (3, 6000)],
        fs=8000,
        f_max=40000,
        fc=6000,
        sauver_dossier=DOSSIER_EXPORT,
    )

    # Vérification numérique par FFT sur l'exercice 4
    verifier_par_fft(
        nom="Exercice 4",
        dc=1.0,
        composantes=[(1, 2000), (2, 4000), (3, 6000)],
        fs=8000,
        N=1024,
        sauver_dossier=DOSSIER_EXPORT,
    )
