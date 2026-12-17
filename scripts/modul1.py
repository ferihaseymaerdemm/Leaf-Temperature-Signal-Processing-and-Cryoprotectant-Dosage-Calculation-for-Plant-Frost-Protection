#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 14:13:37 2026

@author: ferihaseymaerdem
"""

import numpy as np


def modul1_sinyal_simulasyonu():
    """
    1. Modül – Gece Boyu Hava ve Yaprak Sıcaklığı Sinyal Simülasyonu.

    Girdi:
        Yok (12 saatlik gece süresi için sabit biyofiziksel parametreler kullanılır).

    Çıktı:
        t (np.ndarray): 0–12 saat arası zaman vektörü (1D, birim: saat)
        T_air (np.ndarray): Hava sıcaklığı dizisi (1D, birim: °C)
        T_leaf_raw (np.ndarray): Sensör gürültülü ham yaprak sıcaklığı dizisi (1D, birim: °C)
    """
    # Testlerde her çalıştırmada tutarlı veri üretmek için sabit tohum (seed)
    np.random.seed(42)

    # 1. Zaman vektörü: 0 - 12 saat arası, 1 dakikalık örnekleme (721 nokta, fs = 60 örnek/saat)
    sure_saat = 12.0
    orneklem_sayisi = 721
    t = np.linspace(0.0, sure_saat, orneklem_sayisi)

    # 2. Hava sıcaklığı modeli (T_air):
    # Gün batımında ~9.3 °C'den başlayıp gece boyunca soğuyan ve gün doğumuna yakın hafif yükselen eğri
    T_air = (
        9.3
        - 10.2 * (1.0 - np.exp(-0.22 * t))
        + 0.45 * np.exp(-(((t - 11.5) / 0.9) ** 2))
    )

    # 3. Temiz yaprak sıcaklığı modeli (T_leaf_clean):
    # Açık gecelerde radyatif ısı kaybı nedeniyle yaprak yüzeyi havadan 0.8 - 1.5 °C daha soğuktur
    radyatif_fark = 0.8 + 0.7 * (1.0 - np.exp(-0.3 * t))

    # Gece yarısına doğru soğuk hava çökmesi (4. modüldeki >1.5 °C/saat soğuma hızı eşiğini tetikler)
    ani_soguma_dalgasi = 1.7 / (1.0 + np.exp(-(t - 5.2) / 0.45))

    # Aşırı soğuma / donma ekzotermi tepe noktası (3. modüldeki peak_indices tespiti için)
    # Dokuda buz kristalleri oluşurken açığa çıkan gizli füzyon ısısı geçici bir sıcaklık piki yaratır
    donma_ekzotermi = 0.85 * np.exp(-(((t - 7.8) / 0.16) ** 2))

    T_leaf_clean = T_air - radyatif_fark - ani_soguma_dalgasi + donma_ekzotermi

    # 4. Sensör gürültüsü (2. modüldeki Butterworth filtresinin temizleyeceği yüksek frekanslı gürültü)
    gurultu_std = 0.35  # °C
    sensor_gurultusu = np.random.normal(loc=0.0, scale=gurultu_std, size=t.shape)
    T_leaf_raw = T_leaf_clean + sensor_gurultusu

    return t, T_air, T_leaf_raw


# Modülü tek başına test etmek için (ana dosyaya import edildiğinde çalışmaz)
if __name__ == "__main__":
    t, T_air, T_leaf_raw = modul1_sinyal_simulasyonu()
    print(f"t -> tip: {type(t)}, boyut: {t.shape}, aralık: [{t[0]:.1f}, {t[-1]:.1f}] saat")
    print(f"T_air -> tip: {type(T_air)}, boyut: {T_air.shape}, min/max: [{T_air.min():.2f}, {T_air.max():.2f}] °C")
    print(f"T_leaf_raw -> tip: {type(T_leaf_raw)}, boyut: {T_leaf_raw.shape}, min/max: [{T_leaf_raw.min():.2f}, {T_leaf_raw.max():.2f}] °C")
    