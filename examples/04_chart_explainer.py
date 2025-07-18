"""
04 - Chart & Data Explainer
Jelaskan data dan visualisasi dalam bentuk narasi yang mudah dipahami.
"""

import os
import json
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


def jelaskan_tren(data: dict, judul: str = "", audiens: str = "manajemen") -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": f"Jelaskan data/tren berikut untuk {audiens} dalam bahasa yang mudah dipahami. Sertakan angka spesifik dan insight actionable.",
            },
            {"role": "user", "content": f"Judul: {judul}\nData: {json.dumps(data, ensure_ascii=False, default=str)}"},
        ],
    )
    return response.choices[0].message.content


def narasi_perbandingan(data_a: dict, data_b: dict, label_a: str, label_b: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Bandingkan dua set data dan berikan narasi yang jelas tentang perbedaan dan persamaan utamanya.",
            },
            {
                "role": "user",
                "content": f"{label_a}: {json.dumps(data_a, ensure_ascii=False, default=str)}\n{label_b}: {json.dumps(data_b, ensure_ascii=False, default=str)}",
            },
        ],
    )
    return response.choices[0].message.content


def buat_data_story(df: pd.DataFrame, tema: str) -> str:
    """Buat data storytelling — narasi yang menarik dari data."""
    stats = {
        "total_baris": len(df),
        "periode": f"{df['tanggal'].min()} - {df['tanggal'].max()}" if "tanggal" in df.columns else "N/A",
        "total_revenue": f"Rp {df['total'].sum():,.0f}" if "total" in df.columns else "N/A",
        "highlights": df.groupby("kategori")["total"].sum().to_dict() if "kategori" in df.columns else {},
    }
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Kamu adalah data storyteller. Buat narasi yang menarik dan mudah dipahami dari data berikut, seperti laporan berita.",
            },
            {
                "role": "user",
                "content": f"Tema: {tema}\nData: {json.dumps(stats, ensure_ascii=False, default=str)}",
            },
        ],
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "../data/sample_sales.csv")
    df = pd.read_csv(data_path)

    print("=== Jelaskan Tren Bulanan ===")
    revenue_bulanan = df.groupby(pd.to_datetime(df["tanggal"]).dt.strftime("%Y-%m"))["total"].sum().to_dict()
    print(jelaskan_tren(revenue_bulanan, "Revenue Bulanan", "tim penjualan"))

    print("\n=== Perbandingan Wilayah ===")
    jakarta = df[df["wilayah"] == "Jakarta"].groupby("kategori")["total"].sum().to_dict()
    surabaya = df[df["wilayah"] == "Surabaya"].groupby("kategori")["total"].sum().to_dict()
    print(narasi_perbandingan(jakarta, surabaya, "Jakarta", "Surabaya"))

    print("\n=== Data Story ===")
    print(buat_data_story(df, "Performa Penjualan TechStore Q1 2024"))
