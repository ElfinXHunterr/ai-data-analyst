"""
02 - Generate Data Insights dengan AI
Otomatis generate insight, laporan, dan rekomendasi dari data.
"""

import os
import json
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


def hitung_metrik_penjualan(df: pd.DataFrame) -> dict:
    """Hitung metrik penjualan key."""
    return {
        "total_revenue": df["total"].sum(),
        "avg_transaction": df["total"].mean(),
        "top_product": df.groupby("produk")["total"].sum().idxmax(),
        "top_region": df.groupby("wilayah")["total"].sum().idxmax(),
        "top_sales_rep": df.groupby("sales_rep")["total"].sum().idxmax(),
        "revenue_per_category": df.groupby("kategori")["total"].sum().to_dict(),
        "revenue_per_month": df.groupby(pd.to_datetime(df["tanggal"]).dt.month)["total"].sum().to_dict(),
    }


def generate_insight(metrik: dict, konteks: str = "") -> dict:
    """Generate insight dari metrik menggunakan LLM."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": """Kamu adalah business analyst. Analisis metrik penjualan dan berikan:
Return JSON: {
  "highlight_positif": ["3 temuan positif"],
  "highlight_negatif": ["2 area yang perlu perhatian"],
  "rekomendasi": ["3-5 rekomendasi actionable"],
  "prediksi_bulan_depan": "prediksi singkat",
  "executive_summary": "ringkasan 2-3 kalimat untuk manajemen"
}""",
            },
            {
                "role": "user",
                "content": f"Metrik:\n{json.dumps(metrik, ensure_ascii=False, default=str)}\n\nKonteks: {konteks}",
            },
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def buat_laporan_markdown(df: pd.DataFrame, insight: dict) -> str:
    """Buat laporan markdown dari data dan insight."""
    total_rev = df["total"].sum()
    top_cat = df.groupby("kategori")["total"].sum()

    laporan = f"""# Laporan Penjualan

## Ringkasan Eksekutif
{insight.get("executive_summary", "")}

## Metrik Utama
- **Total Revenue**: Rp {total_rev:,.0f}
- **Rata-rata Transaksi**: Rp {df['total'].mean():,.0f}
- **Total Transaksi**: {len(df)} transaksi
- **Periode**: {df['tanggal'].min()} s/d {df['tanggal'].max()}

## Revenue per Kategori
{chr(10).join([f"- **{k}**: Rp {v:,.0f}" for k, v in top_cat.items()])}

## Temuan Positif
{chr(10).join([f"- {h}" for h in insight.get("highlight_positif", [])])}

## Area yang Perlu Perhatian
{chr(10).join([f"- {h}" for h in insight.get("highlight_negatif", [])])}

## Rekomendasi
{chr(10).join([f"{i+1}. {r}" for i, r in enumerate(insight.get("rekomendasi", []))])}

## Prediksi
{insight.get("prediksi_bulan_depan", "")}
"""
    return laporan


if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "../data/sample_sales.csv")
    df = pd.read_csv(data_path)

    print("=== Hitung Metrik ===")
    metrik = hitung_metrik_penjualan(df)
    for k, v in metrik.items():
        if not isinstance(v, dict):
            print(f"  {k}: {v}")

    print("\n=== Generate Insight ===")
    insight = generate_insight(metrik, konteks="Data penjualan Q1 2024 TechStore")
    print(json.dumps(insight, indent=2, ensure_ascii=False))

    print("\n=== Laporan Markdown ===")
    laporan = buat_laporan_markdown(df, insight)
    print(laporan)
