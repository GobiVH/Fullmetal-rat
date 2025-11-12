# %% [markdown]
# # Analyse LFP et Theta Resets - Neuralynx

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import struct
from scipy import signal
from scipy.signal import hilbert, spectrogram
from scipy.stats import gaussian_kde
import neo 

# %%
base_path = r"C:\Users\gobib\OneDrive\Desktop\DESU\Fullmetal rat\Fullmetal rat\LCE\0304_LCE"
position_file_matlab = r"C:\Users\gobib\OneDrive\Desktop\DESU\Fullmetal rat\Fullmetal rat\LCE\0304_LCE\VT1.nvt"
lfp_file_matlab = r"C:\Users\gobib\OneDrive\Desktop\DESU\Fullmetal rat\Fullmetal rat\LCE\0304_LCE\CSC50-01.ncs"

# %%
# =============================================================================
# FONCTIONS DE POSITION ADAPTÉES AU MATLAB SCRIPTNEURAMAT_DOORCELLS_V2
# =============================================================================

def ExtractNlxPos_Matlab(inputfilePos, target_duration_sec=None):
    
    if not os.path.isabs(inputfilePos):
        inputfilePos = os.path.join(base_path, inputfilePos)
    
    try:
        with open(inputfilePos, 'rb') as f:
            # Ignorer l'en-tête Neuralynx (16384 bytes)
            f.seek(16384)
            
            timestamps = []
            x_coords = []
            y_coords = []
            
            print(" LECTURE COMPLÈTE DU FICHIER POSITION...")
            record_count = 0
            
            while True:
                data = f.read(64)  # Taille record VT
                if len(data) < 64:
                    break
                
                try:
                    # Timestamp (8 bytes)
                    timestamp = struct.unpack('<Q', data[0:8])[0]
                    
                    # Coordonnées LEDs (16 targets × 2 bytes)
                    targets = struct.unpack('<16H', data[8:40])
                    
                    # Prendre le premier couple (x,y) valide
                    for j in range(0, 16, 2):
                        x, y = targets[j], targets[j+1]
                        if (x > 0 and y > 0 and x < 4000 and y < 4000 and timestamp > 0):
                            timestamps.append(timestamp)  # GARDER TOUS LES TIMESTAMPS
                            x_coords.append(x)
                            y_coords.append(y)
                            break
                    
                    record_count += 1
                    
                    # Affichage progrès tous les 1000 enregistrements
                    if record_count % 1000 == 0:
                        print(f"   Lu {record_count} enregistrements, {len(timestamps)} points valides...")
                
                except struct.error:
                    continue
            
            print(f" LECTURE TERMINÉE: {record_count} enregistrements, {len(timestamps)} points valides")
            
            if len(timestamps) == 0:
                return np.array([]), np.array([])
            
            # Convertir en arrays
            timestamps = np.array(timestamps, dtype=np.float64)
            x_coords = np.array(x_coords, dtype=np.float64)
            y_coords = np.array(y_coords, dtype=np.float64)

            # DIAGNOSTIC COMPLET DES TIMESTAMPS
            print(f"\n ANALYSE TIMESTAMPS BRUTS:")
            print(f"   Premier timestamp: {timestamps[0]:.0f}")
            print(f"   Dernier timestamp: {timestamps[-1]:.0f}")
            print(f"   Nombre total: {len(timestamps)}")
            
            # Calculer durée BRUTE
            duration_brute_us = timestamps[-1] - timestamps[0]
            duration_brute_sec = duration_brute_us / 1e6
            duration_brute_min = duration_brute_sec / 60
            
            print(f"   Durée BRUTE: {duration_brute_sec:.1f} sec ({duration_brute_min:.2f} min)")
            
            # NORMALISATION INTELLIGENTE (seulement si nécessaire)
            timestamps_processed = timestamps.copy()
            
            # 1. Normaliser à 0 si timestamps très grands
            if timestamps_processed[0] > 1e12:
                print(f"\n NORMALISATION (démarrage à 0):")
                timestamps_processed = timestamps_processed - timestamps_processed[0]
                print(f"   Nouveaux: 0 à {timestamps_processed[-1]:.0f}")
            
            # 2. Calculer nouvelle durée
            duration_us = timestamps_processed[-1] - timestamps_processed[0]
            duration_sec = duration_us / 1e6
            duration_min = duration_sec / 60
            
            print(f"\ DURÉE APRÈS NORMALISATION:")
            print(f"   {duration_sec:.1f} secondes ({duration_min:.2f} minutes)")
            
            # 3. SEULEMENT corriger si durée VRAIMENT aberrante (> 24h)
            if duration_sec > 86400:  # Plus de 24 heures
                print(f"\n  DURÉE ABERRANTE: {duration_sec/3600:.1f} heures")
                print(f"   Correction nécessaire...")
                
                # Essayer différentes corrections
                if duration_sec > 1e6:  # Timestamps en nanosecondes
                    timestamps_processed = timestamps_processed / 1000
                    duration_sec = (timestamps_processed[-1] - timestamps_processed[0]) / 1e6
                    print(f"   Correction nanosec → microsec: {duration_sec/60:.1f} min")
                    
                elif target_duration_sec is not None:
                    scale_factor = duration_sec / target_duration_sec
                    timestamps_processed = timestamps_processed / scale_factor
                    duration_sec = target_duration_sec
                    print(f"   Synchronisation LFP: {duration_sec/60:.1f} min")
            
            # 4. Vérification finale
            final_duration_sec = (timestamps_processed[-1] - timestamps_processed[0]) / 1e6
            final_duration_min = final_duration_sec / 60
            
            print(f"\n DURÉE FINALE:")
            print(f"   {final_duration_sec:.1f} secondes ({final_duration_min:.2f} minutes)")
            
            # Calculer l'angle de direction (comme dans MATLAB)
            if len(x_coords) > 1:
                dx = np.diff(x_coords)
                dy = np.diff(y_coords)
                Angle = np.arctan2(dy, dx) * 180 / np.pi  # En degrés
                Angle = np.append(Angle, Angle[-1])
            else:
                Angle = np.array([0])
            
            # Matrice de position [timestamps, x, y] - TIMESTAMPS EN MICROSECONDES
            PosMtx = np.column_stack([timestamps_processed, x_coords, y_coords])
            
            print(f" Position MATLAB: {len(PosMtx)} points sur {final_duration_sec:.1f}s")
            print(f"   Timestamps: {timestamps_processed[0]:.0f} à {timestamps_processed[-1]:.0f} μs")
            
            return PosMtx, Angle
            
    except Exception as e:
        print(f" Erreur lecture position: {e}")
        return np.array([]), np.array([])

# %%
# =============================================================================
# FONCTIONS LFP ADAPTÉES AU MATLAB SCRIPTNEURAMAT_DOORCELLS_V2
# =============================================================================

def process_LFP_Matlab(EEG, EEGfrequency):
    """
    Traitement LFP avec paramètres MATLAB ScriptNeuraMat_doorcells_V2
    """
    if EEG.size == 0:
        return None, None, None
    
    # PARAMÈTRES MATLAB EXACTS
    Fs = int(EEGfrequency)  # 30000 Hz
    Downsampling_frequency = 100  # Fréquence cible MATLAB
    
    print(f" TRAITEMENT LFP (paramètres MATLAB):")
    print(f"   Fs original: {Fs} Hz")
    print(f"   Downsampling: {Downsampling_frequency} Hz")
    
    # Extraire signal et timestamps
    EEGvalues = EEG[:, 1]
    timestamps_us = EEG[:, 0]  # EN MICROSECONDES
    
    # RESAMPLING (comme MATLAB)
    if Fs > Downsampling_frequency:
        resampling_factor = Downsampling_frequency / Fs
        n_samples_new = int(len(EEGvalues) * resampling_factor)
        
        EEGvalues_resampled = signal.resample(EEGvalues, n_samples_new)
        timestamps_resampled = signal.resample(timestamps_us, n_samples_new)
        
        print(f"   Échantillons: {len(EEGvalues)} → {len(EEGvalues_resampled)}")
    else:
        EEGvalues_resampled = EEGvalues
        timestamps_resampled = timestamps_us
    
    # Créer matrice LFP [timestamps_μs, amplitude] - FORMAT MATLAB
    LFP_tot = np.column_stack([timestamps_resampled, EEGvalues_resampled])
    
    # CONVERSION EN SECONDES pour certaines analyses (comme MATLAB)
    timestamps_sec = timestamps_resampled / 1e6
    
    print(f" LFP traité (format MATLAB):")
    print(f"   Timestamps: {timestamps_resampled[0]:.0f} à {timestamps_resampled[-1]:.0f} μs")
    print(f"   Durée: {(timestamps_resampled[-1] - timestamps_resampled[0])/1e6:.1f} sec")
    
    return LFP_tot, timestamps_sec, Downsampling_frequency

def FilterLFP_Matlab(LFP_tot, cutoff, mode, band):
    """
    Filtrage LFP avec paramètres MATLAB ScriptNeuraMat_doorcells_V2
    """
    from scipy.signal import butter, filtfilt
    
    if mode == 'passband':
        # PARAMÈTRES MATLAB pour theta: 4-12 Hz
        b, a = butter(4, [band[0]/(cutoff), band[1]/(cutoff)], btype='band')
    else:
        b, a = butter(4, cutoff, btype=mode)
    
    filtered_signal = filtfilt(b, a, LFP_tot[:, 1])
    
    # Retourner [timestamps_μs, signal_filtré] - FORMAT MATLAB
    return np.column_stack([LFP_tot[:, 0], filtered_signal])


# %%
# =============================================================================
# FONCTIONS THETA RESET ADAPTÉES AU MATLAB SCRIPTNEURAMAT_DOORCELLS_V2
# =============================================================================

def detect_theta_resets_Matlab(LFP_theta, timestamps_sec, threshold_percentile=95):
    """
    Détection theta resets compatible ScriptNeuraMat_doorcells_V2.m
    PARAMÈTRES MATLAB EXACTS
    """
    print(f" Détection theta resets (paramètres MATLAB)")
    print(f"   Seuil: {threshold_percentile}e percentile")
    
    # MÉTHODE MATLAB: Transformée de Hilbert
    analytic_signal = hilbert(LFP_theta[:, 1])
    instantaneous_phase = np.unwrap(np.angle(analytic_signal))
    
    # PARAMÈTRES MATLAB: Vitesse de phase
    phase_velocity = np.diff(instantaneous_phase)
    
    # SEUIL MATLAB
    reset_threshold = np.percentile(np.abs(phase_velocity), threshold_percentile)
    
    # Détecter resets
    reset_indices = np.where(np.abs(phase_velocity) > reset_threshold)[0]
    
    if len(reset_indices) > 0:
        # TIMESTAMPS EN SECONDES (comme MATLAB)
        reset_times = timestamps_sec[reset_indices]
        
        print(f" {len(reset_times)} theta resets détectés")
        print(f"   Seuil utilisé: {reset_threshold:.3f}")
        print(f"   Premier reset: {reset_times[0]:.3f} sec")
        print(f"   Dernier reset: {reset_times[-1]:.3f} sec")
    else:
        reset_times = np.array([])
        print(" Aucun theta reset détecté")
    
    return reset_times, instantaneous_phase

def get_theta_reset_positions_Matlab(reset_times, posx, posy, posts):
    """
    Synchronisation theta resets - positions avec paramètres MATLAB
    SYNCHRONISATION COMME SCRIPTNEURAMAT_DOORCELLS_V2
    """
    print(f" Synchronisation theta resets - positions (MATLAB)")
    
    if len(reset_times) == 0:
        return np.array([]), np.array([])
    
    # DIAGNOSTIC SYNCHRONISATION MATLAB
    print(f"   Reset times: {reset_times[0]:.3f} à {reset_times[-1]:.3f} sec")
    print(f"   Position times: {posts[0]:.1f} à {posts[-1]:.1f} ms")
    
    # CONVERSION RESET TIMES EN MILLISECONDES (format position MATLAB)
    reset_times_ms = reset_times * 1000  # sec → ms
    
    reset_x = []
    reset_y = []
    
    # PARAMÈTRES MATLAB: tolérance synchronisation
    tolerance_ms = 50  # Tolérance MATLAB (50 ms)
    
    valid_count = 0
    
    for i, reset_time_ms in enumerate(reset_times_ms):
        # Trouver position la plus proche (MÉTHODE MATLAB)
        time_diffs = np.abs(posts - reset_time_ms)
        idx = np.argmin(time_diffs)
        min_diff = time_diffs[idx]
        
        if min_diff < tolerance_ms:
            reset_x.append(posx[idx])
            reset_y.append(posy[idx])
            valid_count += 1
    
    print(f" {valid_count}/{len(reset_times)} theta resets synchronisés")
    print(f"   Tolérance: {tolerance_ms} ms")
    
    return np.array(reset_x), np.array(reset_y)


# %%
# =============================================================================
# LECTURE DIRECTE DES FICHIERS .NCS NEURALYNX (SIGNAL COMPLET)
# =============================================================================

def ExtractNlxEEG_DirectBinary(inputfileEEG):
    """
    Lecture directe des fichiers .ncs Neuralynx en binaire pour récupérer TOUT le signal
    Basé sur la structure des fichiers Neuralynx .ncs
    """
    import struct
    
    print(f" LECTURE DIRECTE DU FICHIER .NCS: {inputfileEEG}")
    
    if not os.path.exists(inputfileEEG):
        raise FileNotFoundError(f"Fichier non trouvé: {inputfileEEG}")
    
    try:
        with open(inputfileEEG, 'rb') as f:
            # Lire l'en-tête Neuralynx (16384 bytes)
            header = f.read(16384).decode('latin-1', errors='ignore')
            print(f" En-tête lu: {len(header)} caractères")
            
            # Extraire la fréquence d'échantillonnage depuis l'en-tête
            sampling_rate = 30000  # Valeur par défaut
            for line in header.split('\n'):
                if '-SamplingFrequency' in line:
                    try:
                        sampling_rate = float(line.split()[-1])
                        break
                    except:
                        pass
            
            print(f" Fréquence d'échantillonnage détectée: {sampling_rate} Hz")
            
            # Lire tous les enregistrements de données
            timestamps = []
            signal_data = []
            record_count = 0
            
            print(" Lecture des enregistrements de données...")
            
            while True:
                # Structure d'un enregistrement .ncs:
                # - Timestamp (8 bytes, uint64)
                # - Channel number (4 bytes, uint32) 
                # - Sample frequency (4 bytes, uint32)
                # - Number of valid samples (4 bytes, uint32)
                # - Samples (512 samples * 2 bytes each = 1024 bytes, int16)
                
                record_data = f.read(1044)  # 8+4+4+4+1024 = 1044 bytes total
                
                if len(record_data) < 1044:
                    break  # Fin du fichier
                
                try:
                    # Décomposer l'enregistrement
                    timestamp = struct.unpack('<Q', record_data[0:8])[0]  # uint64 little-endian
                    channel_num = struct.unpack('<I', record_data[8:12])[0]  # uint32
                    sample_freq = struct.unpack('<I', record_data[12:16])[0]  # uint32
                    num_valid = struct.unpack('<I', record_data[16:20])[0]  # uint32
                    
                    # Lire les 512 échantillons (int16)
                    samples = struct.unpack('<512h', record_data[20:1044])  # 512 int16
                    
                    # Ajouter seulement les échantillons valides
                    valid_samples = samples[:min(num_valid, 512)]
                    
                    # Créer les timestamps pour chaque échantillon
                    if len(valid_samples) > 0:
                        for i, sample in enumerate(valid_samples):
                            # Timestamp en microsecondes pour chaque échantillon
                            sample_timestamp = timestamp + (i * 1e6 / sampling_rate)
                            timestamps.append(sample_timestamp)
                            signal_data.append(sample)
                    
                    record_count += 1
                    
                    # Affichage du progrès tous les 10000 enregistrements
                    if record_count % 10000 == 0:
                        print(f"   Lu {record_count} enregistrements, {len(signal_data)} échantillons...")
                
                except struct.error as e:
                    print(f"  Erreur lecture enregistrement {record_count}: {e}")
                    continue
            
            print(f" LECTURE TERMINÉE:")
            print(f"   Enregistrements lus: {record_count}")
            print(f"   Échantillons totaux: {len(signal_data)}")
            
            if len(signal_data) == 0:
                raise ValueError("Aucune donnée trouvée dans le fichier")
            
            # Convertir en numpy arrays
            timestamps = np.array(timestamps, dtype=np.float64)
            signal_data = np.array(signal_data, dtype=np.float64)
            
            # Calculer la durée réelle
            duration_microsec = timestamps[-1] - timestamps[0]
            duration_sec = duration_microsec / 1e6
            duration_min = duration_sec / 60
            
            print(f" SIGNAL COMPLET RÉCUPÉRÉ:")
            print(f"   Durée: {duration_sec:.2f} secondes ({duration_min:.2f} minutes)")
            print(f"   Timestamps: {timestamps[0]:.0f} à {timestamps[-1]:.0f} microsec")
            print(f"   Fréquence effective: {len(signal_data)/duration_sec:.1f} Hz")
            
            # Créer la matrice EEG
            EEG = np.column_stack([timestamps, signal_data])
            
            return EEG, sampling_rate
            
    except Exception as e:
        print(f" Erreur lecture directe: {e}")
        raise


# %%
# cette fonction permet de filtrer le bruit et de lisser les données de position 

def posdata_Matlab(PosMtx, threshold=400, shape='square', binWidth=4):
    """
    Fonction de traitement des données de position compatible MATLAB.
    Retourne : posx, posy, posts, mapAxis, visited
    """
    if PosMtx.size == 0:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    timestamps_us = PosMtx[:, 0]
    posx = PosMtx[:, 1]
    posy = PosMtx[:, 2]

    # Suppression des sauts
    valid_idx = np.ones(len(posx), dtype=bool)
    for i in range(1, len(posx)):
        if (np.abs(posx[i] - posx[i-1]) > threshold or np.abs(posy[i] - posy[i-1]) > threshold):
            valid_idx[i] = False
    posx = posx[valid_idx]
    posy = posy[valid_idx]
    timestamps_us = timestamps_us[valid_idx]

    # Filtrage spatial
    spatial_valid = (posx > 150) & (posx < 1100) & (posy > 150) & (posy < 1100)
    posx = posx[spatial_valid]
    posy = posy[spatial_valid]
    timestamps_us = timestamps_us[spatial_valid]

    # Lissage simple (span=14)
    span = 14
    posx_smooth = posx.copy()
    posy_smooth = posy.copy()
    for i in range(span//2, len(posx) - span//2):
        posx_smooth[i] = np.nanmean(posx[i-span//2:i+span//2+1])
        posy_smooth[i] = np.nanmean(posy[i-span//2:i+span//2+1])

    # Centrage
    if shape == 'square':
        center_x = (np.nanmax(posx_smooth) + np.nanmin(posx_smooth)) / 2
        center_y = (np.nanmax(posy_smooth) + np.nanmin(posy_smooth)) / 2
        posx_centered = posx_smooth - center_x
        posy_centered = posy_smooth - center_y
    else:
        posx_centered = posx_smooth
        posy_centered = posy_smooth

    # MapAxis et visited (optionnel, version simple)
    obsSLength = max(np.nanmax(posx_centered) - np.nanmin(posx_centered), np.nanmax(posy_centered) - np.nanmin(posy_centered))
    bins = int(np.ceil(obsSLength / binWidth)) + 2
    sLength = binWidth * bins
    mapAxis = np.arange(-sLength/2 + binWidth/2, sLength/2, binWidth)
    N = len(mapAxis)
    visited = np.zeros((N, N))

    # Timestamps en ms
    posts = timestamps_us / 1000

    return posx_centered, posy_centered, posts, mapAxis, visited

# %%
# =============================================================================
# 1. ANALYSE TRAJECTOIRES - PARAMÈTRES MATLAB
# =============================================================================


# PARAMÈTRES MATLAB EXACTS
threshold_matlab = 400          # Seuil suppression sauts (MATLAB)
shape_matlab = 'square'         # Forme environnement (MATLAB)
binWidth_matlab = 4            # Largeur bins spatiaux (MATLAB)


print(f"PARAMÈTRES MATLAB:")
print(f"Threshold: {threshold_matlab} pixels")
print(f"Shape: {shape_matlab}")
print(f"BinWidth: {binWidth_matlab}")

# EXTRACTION ET TRAITEMENT POSITION
print(f"\n EXTRACTION POSITION (MATLAB):")
PosMtx_matlab, Angle_matlab = ExtractNlxPos_Matlab(position_file_matlab)

if PosMtx_matlab.size > 0:
    # Traitement position avec paramètres MATLAB
    posx_matlab, posy_matlab, posts_matlab, mapAxis_matlab, visited_matlab = posdata_Matlab(
        PosMtx_matlab, threshold_matlab, shape_matlab, binWidth_matlab)
    
    posts_33ms = np.arange(posts_matlab[0], posts_matlab[-1], 33)
    posx_33ms = np.interp(posts_33ms, posts_matlab, posx_matlab)
    posy_33ms = np.interp(posts_33ms, posts_matlab, posy_matlab)
    
    print(f" Position traitée (MATLAB): {len(posx_matlab)} points")
    print(f"   Timestamps posts: {posts_matlab[0]:.1f} à {posts_matlab[-1]:.1f} ms")
    
    # VISUALISATION TRAJECTOIRES
    plt.figure(figsize=(12, 10))
    
    # Trajectoire complète
    plt.plot(posx_matlab, posy_matlab, 'b-', linewidth=1.5, alpha=0.8, label='Trajectoire complète')
        
    plt.tight_layout()
    plt.show()

# %%
# =============================================================================
# 2. ANALYSE SPECTROGRAMME LFP - SESSION COMPLÈTE
# =============================================================================

print("\n ANALYSE SPECTROGRAMME LFP (MATLAB)")
print("=" * 60)

# EXTRACTION LFP
lfp_path_matlab = os.path.join(base_path, lfp_file_matlab)

if os.path.exists(lfp_path_matlab):
    EEG_matlab, EEGfrequency_matlab = ExtractNlxEEG_DirectBinary(lfp_path_matlab)
    
    if EEG_matlab.size > 0:
        # Traitement LFP avec paramètres MATLAB
        LFP_tot_matlab, timestamps_sec_matlab, Downsampling_frequency_matlab = process_LFP_Matlab(
            EEG_matlab, EEGfrequency_matlab)
        
        print(f"   Fréquence finale: {Downsampling_frequency_matlab} Hz")
        print(f"   Durée: {(timestamps_sec_matlab[-1] - timestamps_sec_matlab[0])/60:.1f} min")
        
        # CALCUL SPECTROGRAMME
        print(f"\n CALCUL SPECTROGRAMME:")
        
        duree_minutes = 10
        n_samples_10min = int(Downsampling_frequency_matlab * 60 * duree_minutes)
        signal_10min = LFP_tot_matlab[:n_samples_10min, 1]
        timestamps_10min = timestamps_sec_matlab[:n_samples_10min]

        # Paramètres spectrogramme
        nperseg = 256  # Fenêtre temporelle
        noverlap = 128  # Chevauchement
        
        frequencies, times, Sxx = spectrogram(
            LFP_tot_matlab[:, 1], 
            fs=Downsampling_frequency_matlab,
            nperseg=nperseg,
            noverlap=noverlap,
            mode='psd'
        )
        
        # Ajuster les temps au timestamps réels
        times_adjusted = timestamps_10min[0] + times

        
        # VISUALISATION SPECTROGRAMME
        plt.figure(figsize=(15, 10))
        
        # Spectrogramme complet
        plt.subplot(2, 1, 1)
        im = plt.pcolormesh(times_adjusted/60, frequencies, 10*np.log10(Sxx), 
                           shading='gouraud', cmap='viridis')
        plt.ylabel('Fréquence (Hz)', fontsize=12)
        plt.title('SPECTROGRAMME LFP - SESSION COMPLÈTE', fontsize=14, fontweight='bold')
        plt.ylim(0, 50)  # Focus sur les basses fréquences
        plt.colorbar(im, label='Puissance (dB)')
        
        # Zoom sur bande theta (4-12 Hz)
        plt.subplot(2, 1, 2)
        theta_mask = (frequencies >= 4) & (frequencies <= 12)
        im2 = plt.pcolormesh(times_adjusted/60, frequencies[theta_mask], 
                            10*np.log10(Sxx[theta_mask, :]), 
                            shading='gouraud', cmap='plasma')
        plt.xlabel('Temps (minutes)', fontsize=12)
        plt.ylabel('Fréquence (Hz)', fontsize=12)
        plt.title('BANDE THETA (4-12 Hz)', fontsize=12, fontweight='bold')
        plt.colorbar(im2, label='Puissance (dB)')
        
        plt.tight_layout()
        plt.show()
        
        # Statistiques spectrales
        duration_min = (timestamps_sec_matlab[-1] - timestamps_sec_matlab[0]) / 60
        print(f"\n STATISTIQUES SPECTRALES:")
        print(f"   Durée analysée: {duration_min:.1f} minutes")
        print(f"   Résolution fréquentielle: {frequencies[1] - frequencies[0]:.2f} Hz")
        print(f"   Résolution temporelle: {times[1] - times[0]:.2f} s")
        print(f"   Bande theta (4-12 Hz) couverte")
        
    else:
        print(" Pas de données LFP")
        LFP_tot_matlab = timestamps_sec_matlab = None
else:
    print(f" Fichier LFP non trouvé: {lfp_path_matlab}")
    LFP_tot_matlab = timestamps_sec_matlab = None

# %%
# =============================================================================
# 3. DÉTECTION THETA RESETS ET LOCALISATION SPATIALE
# =============================================================================

print("\n DÉTECTION ET LOCALISATION THETA RESETS")
print("=" * 60)

# Vérifier que les données sont disponibles
if LFP_tot_matlab is not None and len(posx_matlab) > 0:
    
    # FILTRAGE THETA
    print(f" FILTRAGE THETA (4-12 Hz):")
    LFP_theta_matlab = FilterLFP_Matlab(
        LFP_tot_matlab, Downsampling_frequency_matlab/2, 'passband', [4, 12])
    
    print(f" Filtrage theta réussi: 4-12 Hz")
    
    # DÉTECTION THETA RESETS
    print(f"\n DÉTECTION THETA RESETS:")
    reset_times_matlab, phase_matlab = detect_theta_resets_Matlab(
        LFP_theta_matlab, timestamps_sec_matlab, threshold_percentile=95)
    
    if len(reset_times_matlab) > 0:
        # SYNCHRONISATION SPATIALE
        print(f"\n SYNCHRONISATION SPATIALE:")
        reset_x_matlab, reset_y_matlab = get_theta_reset_positions_Matlab(
            reset_times_matlab, posx_matlab, posy_matlab, posts_matlab)
        
        if len(reset_x_matlab) > 0:
            # VISUALISATION FINALE : TRAJECTOIRE + THETA RESETS
            plt.figure(figsize=(15, 12))
            
            # Trajectoire de base
            plt.plot(posx_matlab, posy_matlab, 'k-', linewidth=1.5, alpha=0.7, 
                    label='Trajectoire')
            
            # Theta resets superposés
            plt.scatter(reset_x_matlab, reset_y_matlab, c='red', s=50, marker='o', 
                       label=f'Theta resets (n={len(reset_x_matlab)})', 
                       zorder=5, alpha=0.9, edgecolors='darkred', linewidth=0.8)
            
            # Points début/fin
            plt.scatter(posx_matlab[0], posy_matlab[0], c='green', s=120, marker='o', 
                       label='Début', zorder=6, edgecolors='darkgreen', linewidth=2)
            plt.scatter(posx_matlab[-1], posy_matlab[-1], c='blue', s=120, marker='s', 
                       label='Fin', zorder=6, edgecolors='darkblue', linewidth=2)
            
            plt.xlabel('Position X (pixels)', fontsize=12)
            plt.ylabel('Position Y (pixels)', fontsize=12)
            plt.title(f'THETA RESETS - LOCALISATION SPATIALE\n{len(reset_x_matlab)} événements détectés', 
                     fontsize=14, fontweight='bold')
            plt.legend(fontsize=11)
            plt.axis('equal')
            plt.grid(True, alpha=0.3)
            
            # Statistiques complètes
            duration_session = (timestamps_sec_matlab[-1] - timestamps_sec_matlab[0]) / 60
            freq_resets = len(reset_times_matlab) / (timestamps_sec_matlab[-1] - timestamps_sec_matlab[0])
            
            info_text = f'RÉSULTATS MATLAB:\n'
            info_text += f'• Session: {duration_session:.1f} min\n'
            info_text += f'• Theta resets: {len(reset_times_matlab)}\n'
            info_text += f'• Localisés: {len(reset_x_matlab)}\n'
            info_text += f'• Fréquence: {freq_resets:.3f} Hz\n'
            info_text += f'• Succès sync: {len(reset_x_matlab)/len(reset_times_matlab)*100:.1f}%\n'
            info_text += f'• Paramètres MATLAB ✓'
            
            plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes, 
                    fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.9))
            
            plt.tight_layout()
            plt.show()
            
            print(f"    Trajectoire: {len(posx_matlab)} points")
            print(f"    LFP: {duration_session:.1f} min analysées")
            print(f"    Theta resets: {len(reset_x_matlab)} localisés")
            print(f"   Fréquence: {freq_resets:.3f} Hz")
            print(f"    Paramètres identiques à ScriptNeuraMat_doorcells_V2")
            
        else:
            print(" Aucun theta reset synchronisé spatialement")
    else:
        print(" Aucun theta reset détecté")
        
else:
    print(" Données manquantes (LFP ou position)")
    if LFP_tot_matlab is None:
        print("   - Pas de données LFP")
    if len(posx_matlab) == 0:
        print("   - Pas de données position")

# %%
# =============================================================================
# FONCTIONS pour FFT 
# =============================================================================

def myFFT(LFP, Downsampling_frequency):
    """Calculate FFT of LFP signal"""
    fft_vals = np.fft.fft(LFP)
    fft_freq = np.fft.fftfreq(len(LFP), 1/Downsampling_frequency)
    
    # Take only positive frequencies
    pos_idx = fft_freq > 0
    fft_freq_pos = fft_freq[pos_idx]
    fft_vals_pos = np.abs(fft_vals[pos_idx])
    
    return np.column_stack([fft_freq_pos, fft_vals_pos])

def FilterLFP(LFP_tot, cutoff, mode, band):
    """Filter LFP signal"""
    from scipy.signal import butter, filtfilt
    
    if mode == 'passband':
        b, a = butter(4, [band[0]/(cutoff), band[1]/(cutoff)], btype='band')
    else:
        b, a = butter(4, cutoff, btype=mode)
    
    filtered_signal = filtfilt(b, a, LFP_tot[:, 1])
    return np.column_stack([LFP_tot[:, 0], filtered_signal])

def hilbert_instfreq(LFP_theta, Downsampling_frequency):
    """Calculate instantaneous frequency using Hilbert transform"""
    analytic_signal = hilbert(LFP_theta)
    instantaneous_phase = np.unwrap(np.angle(analytic_signal))
    instantaneous_frequency = np.diff(instantaneous_phase) / (2.0 * np.pi) * Downsampling_frequency
    
    return instantaneous_frequency, None


