"""
VisionTraffic MVP - Synthetic Database Generator
=================================================
Creates vision_traffic_mvp.db with 5,000 linked synthetic records across
three tables: owners, vehicles, financials.

All data is fake (Faker library) - safe to use for hackathon demos.
Run once: python generate_db.py
"""
import sqlite3
import random
import os
from faker import Faker

DB_FILE = 'vision_traffic_mvp.db'
NUM_RECORDS = 5000

# Remove old DB if present (clean rebuild each run)
if os.path.exists(DB_FILE):
    os.remove(DB_FILE)
    print(f"Removed old {DB_FILE}")

fake = Faker('en_IN')
conn = sqlite3.connect(DB_FILE)
cursor = conn.cursor()

# --- 1. Create tables ---
cursor.executescript('''
    CREATE TABLE IF NOT EXISTS owners (
        owner_id INTEGER PRIMARY KEY AUTOINCREMENT,
        full_name TEXT NOT NULL,
        phone_number TEXT NOT NULL,
        mock_aadhaar TEXT UNIQUE NOT NULL,
        mock_pan TEXT UNIQUE NOT NULL
    );

    CREATE TABLE IF NOT EXISTS vehicles (
        license_plate TEXT PRIMARY KEY,
        vehicle_description TEXT,
        owner_id INTEGER,
        FOREIGN KEY (owner_id) REFERENCES owners (owner_id)
    );

    CREATE TABLE IF NOT EXISTS financials (
        mock_pan TEXT PRIMARY KEY,
        bank_account_no TEXT NOT NULL,
        account_balance INTEGER NOT NULL,
        FOREIGN KEY (mock_pan) REFERENCES owners (mock_pan)
    );
''')

makes = ["Maruti Swift", "Honda City", "Hyundai Creta", "Tata Nexon",
         "Bajaj Pulsar", "TVS Apache", "Royal Enfield Classic", "Honda Activa"]
colors = ["White", "Silver", "Black", "Red", "Blue", "Grey"]
state_codes = ['DL', 'MH', 'KA', 'TS', 'TN', 'UP', 'WB', 'GJ']

# Track used uniques to guarantee no collisions
used_aadhaar = set()
used_pan = set()
used_plates = set()

def unique_aadhaar():
    while True:
        v = f"{random.randint(1000,9999)}-{random.randint(1000,9999)}-{random.randint(1000,9999)}"
        if v not in used_aadhaar:
            used_aadhaar.add(v)
            return v

def unique_pan():
    while True:
        v = (''.join(random.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ', k=5))
             + f"{random.randint(1000, 9999)}"
             + random.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ'))
        if v not in used_pan:
            used_pan.add(v)
            return v

def unique_plate():
    while True:
        state = random.choice(state_codes)
        rto = f"{random.randint(1, 99):02d}"
        letters = ''.join(random.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ', k=2))
        digits = f"{random.randint(1, 9999):04d}"
        v = f"{state}-{rto}-{letters}-{digits}"
        if v not in used_plates:
            used_plates.add(v)
            return v

# --- 2. Generate records ---
print(f"Generating {NUM_RECORDS} synthetic records...")

for i in range(1, NUM_RECORDS + 1):
    full_name = fake.name()
    phone_number = f"9{random.randint(100000000, 999999999)}"
    mock_aadhaar = unique_aadhaar()
    mock_pan = unique_pan()

    cursor.execute(
        'INSERT INTO owners (full_name, phone_number, mock_aadhaar, mock_pan) VALUES (?, ?, ?, ?)',
        (full_name, phone_number, mock_aadhaar, mock_pan)
    )
    owner_id = cursor.lastrowid

    license_plate = unique_plate()
    vehicle_description = f"{random.choice(makes)} - {random.choice(colors)}"
    cursor.execute(
        'INSERT INTO vehicles (license_plate, vehicle_description, owner_id) VALUES (?, ?, ?)',
        (license_plate, vehicle_description, owner_id)
    )

    bank_account_no = f"{random.randint(1000000000, 9999999999999)}"
    account_balance = random.randint(5000, 500000)
    cursor.execute(
        'INSERT INTO financials (mock_pan, bank_account_no, account_balance) VALUES (?, ?, ?)',
        (mock_pan, bank_account_no, account_balance)
    )

    if i % 1000 == 0:
        print(f"  {i}/{NUM_RECORDS} done")

conn.commit()

# --- 3. Verify counts ---
print("\nVerification:")
for table in ['owners', 'vehicles', 'financials']:
    n = cursor.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
    print(f"  {table}: {n} rows")

# Sample row
sample = cursor.execute('''
    SELECT o.full_name, v.license_plate, v.vehicle_description, f.account_balance
    FROM owners o
    JOIN vehicles v ON o.owner_id = v.owner_id
    JOIN financials f ON o.mock_pan = f.mock_pan
    LIMIT 1
''').fetchone()
print(f"\nSample joined row: {sample}")

conn.close()
print(f"\nSuccess! '{DB_FILE}' created.")
