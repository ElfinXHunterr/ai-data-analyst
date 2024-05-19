"""
03 - SQL Agent: Natural Language ke SQL
Tanya database menggunakan bahasa natural.
"""

import os
import sqlite3
import json
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


def buat_database_dari_csv(csv_path: str, db_path: str = ":memory:", table_name: str = "penjualan") -> sqlite3.Connection:
    df = pd.read_csv(csv_path)
    conn = sqlite3.connect(db_path)
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    return conn


def get_schema(conn: sqlite3.Connection, table_name: str) -> str:
    cursor = conn.execute(f"PRAGMA table_info({table_name})")
    columns = cursor.fetchall()
    schema = f"Tabel: {table_name}\nKolom:\n"
    for col in columns:
        schema += f"  - {col[1]} ({col[2]})\n"
    cursor2 = conn.execute(f"SELECT COUNT(*) FROM {table_name}")
    count = cursor2.fetchone()[0]
    schema += f"Total baris: {count}"
    return schema


def natural_language_to_sql(pertanyaan: str, schema: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": f"""Konversi pertanyaan natural language ke SQL query yang valid.
Schema database:
{schema}

Aturan:
- Hanya gunakan SELECT (tidak INSERT/UPDATE/DELETE)
- Gunakan nama kolom yang ada di schema
- Return HANYA SQL query, tanpa penjelasan""",
            },
            {"role": "user", "content": pertanyaan},
        ],
        temperature=0,
    )
    sql = response.choices[0].message.content.strip()
    sql = sql.replace("```sql", "").replace("```", "").strip()
    return sql


def execute_and_explain(conn: sqlite3.Connection, sql: str, pertanyaan: str) -> dict:
    try:
        df = pd.read_sql_query(sql, conn)
        result_str = df.to_string(index=False) if not df.empty else "Tidak ada data"
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Jelaskan hasil query SQL dalam bahasa Indonesia yang mudah dipahami.",
                },
                {
                    "role": "user",
                    "content": f"Pertanyaan: {pertanyaan}\nSQL: {sql}\nHasil:\n{result_str}",
                },
            ],
        )
        penjelasan = response.choices[0].message.content
        return {"sql": sql, "data": df.to_dict(orient="records"), "penjelasan": penjelasan, "error": None}
    except Exception as e:
        return {"sql": sql, "data": [], "penjelasan": "", "error": str(e)}


class SQLAgent:
    def __init__(self, conn: sqlite3.Connection, table_name: str):
        self.conn = conn
        self.schema = get_schema(conn, table_name)

    def tanya(self, pertanyaan: str) -> dict:
        sql = natural_language_to_sql(pertanyaan, self.schema)
        return execute_and_explain(self.conn, sql, pertanyaan)


if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "../data/sample_sales.csv")
    conn = buat_database_dari_csv(data_path)
    agent = SQLAgent(conn, "penjualan")

    pertanyaan_list = [
        "Siapa sales rep dengan total penjualan terbesar?",
        "Berapa total revenue per kategori produk?",
        "Produk apa yang paling banyak terjual di Jakarta?",
        "Tampilkan 3 transaksi dengan nilai tertinggi",
    ]

    for p in pertanyaan_list:
        print(f"\nQ: {p}")
        result = agent.tanya(p)
        if result["error"]:
            print(f"Error: {result['error']}")
            print(f"SQL: {result['sql']}")
        else:
            print(f"SQL: {result['sql']}")
            print(f"Jawaban: {result['penjelasan'][:200]}...")

    conn.close()
