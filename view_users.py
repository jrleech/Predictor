#!/usr/bin/env python3
"""View all users and their details"""

import sqlite3
import pandas as pd
from src.prediction_database import PredictionDatabase

# Initialize database
db = PredictionDatabase()

# Connect and query
conn = sqlite3.connect(db.db_path)
cursor = conn.cursor()

# Get table schema first
cursor.execute("PRAGMA table_info(users)")
schema = cursor.fetchall()
print("Users table schema:")
for col in schema:
    print(f"  {col}")

# Get all users - adjust based on actual schema
cursor.execute('SELECT * FROM users')
users = cursor.fetchall()
conn.close()

if users:
    print(f"\n📊 All Users ({len(users)} total):")
    for user in users:
        print(f"  {user}")
else:
    print("No users found")
