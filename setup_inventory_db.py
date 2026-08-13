"""
One-time setup: creates a small local SQLite database with sample inventory
data, so the check_inventory tool has something real to query.

Run once:
    python setup_inventory_db.py
"""
import sqlite3

conn = sqlite3.connect("inventory.db")
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS products (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    warehouse TEXT NOT NULL,
    unit_price REAL NOT NULL
)
""")

sample_data = [
    ("SKU-1001", "Wireless Mouse", 340, "Bengaluru", 12.50),
    ("SKU-1002", "Mechanical Keyboard", 58, "Bengaluru", 45.00),
    ("SKU-1003", "USB-C Hub", 12, "Mumbai", 22.75),
    ("SKU-1004", "27-inch Monitor", 4, "Mumbai", 189.99),
    ("SKU-1005", "Webcam 1080p", 210, "Delhi", 29.99),
]

cur.executemany(
    "INSERT OR REPLACE INTO products (sku, name, quantity, warehouse, unit_price) VALUES (?, ?, ?, ?, ?)",
    sample_data,
)
conn.commit()
conn.close()

print("Created inventory.db with sample products:")
for row in sample_data:
    print(f"  {row[0]}: {row[1]} | qty={row[2]} | warehouse={row[3]} | ${row[4]}")
