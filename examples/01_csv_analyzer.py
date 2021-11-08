"""
01 - CSV Analyzer dengan AI
Analisis file CSV otomatis menggunakan pandas + LLM.
"""

import os
import json
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


def describe_dataframe(df: pd.DataFrame) -> str:
    """Buat deskripsi DataFrame untuk LLM."""
    info = {
        "jumlah_baris": len(df),
        "jumlah_kolom": len(df.columns),
        "kolom": list(df.columns),
        "tipe_data": df.dtypes.astype(str).to_dict(),
        "statistik": df.describe(include="all").round(2).to_dict(),
        "sample_5_baris": df.head(5).to_dict(orient="records"),
        "nilai_null": df.isnull().sum().to_dict(),
    }
    return json.dumps(info, ensure_ascii=False, default=str)


def analyze_csv(file_path: str, pertanyaan: str = None) -> str:
    """Analisis file CSV dan jawab pertanyaan."""
    df = pd.read_csv(file_path)
    data_desc = describe_dataframe(df)

    if not pertanyaan:
        pertanyaan = "Berikan analisis komprehensif tentang data ini: temuan utama, tren, anomali, dan rekomendasi."

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Kamu adalah data analyst berpengalaman. Analisis data berikut dan berikan insight yang actionable.",
            },
            {
                "role": "user",
                "content": f"Data:\n{data_desc}\n\nPertanyaan: {pertanyaan}",
            },
        ],
    )
    return response.choices[0].message.content


def auto_eda(file_path: str) -> dict:
    """Automated Exploratory Data Analysis."""
    df = pd.read_csv(file_path)
    pertanyaan_list = [
        "Apa kolom/fitur terpenting dalam dataset ini?",
        "Apakah ada tren atau pola yang menarik?",
        "Apakah ada data yang mencurigakan atau anomali?",
        "Apa kesimpulan utama dan rekomendasi dari data ini?",
    ]

    results = {}
    for p in pertanyaan_list:
        results[p] = analyze_csv(file_path, p)
    return results


if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "../data/sample_sales.csv")
    df = pd.read_csv(data_path)

    print("=== Info Dataset ===")
    print(f"Shape: {df.shape}")
    print(f"Kolom: {list(df.columns)}")
    print(f"\nSample:\n{df.head(3)}")

    print("\n=== Analisis Umum ===")
    hasil = analyze_csv(data_path)
    print(hasil[:500] + "...")

    print("\n=== Pertanyaan Spesifik ===")
    pertanyaan = [
        "Siapa sales rep dengan performa terbaik?",
        "Kategori produk mana yang paling laris?",
        "Wilayah mana yang memiliki total penjualan terbesar?",
    ]
    for p in pertanyaan:
        print(f"\nQ: {p}")
        jawaban = analyze_csv(data_path, p)
        print(f"A: {jawaban[:200]}...")
