import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def preprocess_data(input_path, output_dir):
    # Membuat folder output jika belum ada
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Folder {output_dir} berhasil dibuat.")

    # 1. Memuat Data
    df = pd.read_csv(input_path)
    print("Data berhasil dimuat.")

    # 2. Menangani Data Duplikat
    df = df.drop_duplicates()
    
    # 3. Menangani Missing Values (Mean Imputation)
    imputer = SimpleImputer(strategy='mean')
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    
    # 4. Normalisasi/Standarisasi Fitur
    X = df_imputed.drop('Potability', axis=1)
    y = df_imputed['Potability']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

    # 5. Gabungkan kembali dengan target
    df_clean = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)

    # 6. Simpan hasil ke folder preprocessing
    output_file = os.path.join(output_dir, 'water_potability_clean.csv')
    df_clean.to_csv(output_file, index=False)
    
    print(f"Preprocessing selesai! Data bersih disimpan di: {output_file}")
    return df_clean

if __name__ == "__main__":
    # Jalankan fungsi otomatisasi
    preprocess_data(
        input_path='../water_potability_raw/water_potability.csv',
        output_dir='water_potability_preprocessing'
    )