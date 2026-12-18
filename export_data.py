import sqlite3
import csv
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'voting_system.db')
OUTPUT_CSV = os.path.join(BASE_DIR, 'Master_Election_Report.csv')

def export_all():
    print("Starting data export...")
    
    voters_data = []
    if os.path.exists(DB_PATH):
        try:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute("""
                SELECT 
                    v.voter_id, 
                    v.name, 
                    v.has_voted, 
                    vt.party_name, 
                    vt.date, 
                    vt.time 
                FROM voters v 
                LEFT JOIN votes vt ON v.voter_id = vt.voter_id
            """)
            voters_data = c.fetchall()
            conn.close()
        except Exception as e:
            print(f"Error reading database: {e}")
            return False, 0
    else:
        print(f"Database {DB_PATH} not found.")
        return False, 0

    try:
        with open(OUTPUT_CSV, mode='w', newline='', encoding='utf-8') as f:
            fieldnames = ['VOTER_ID', 'NAME', 'HAS_VOTED', 'PARTY_VOTED', 'DATE', 'TIME']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            count = 0
            for row in voters_data:
                v_id, name, has_voted, party, vote_date, vote_time = row
                
                writer.writerow({
                    'VOTER_ID': str(v_id),
                    'NAME': name,
                    'HAS_VOTED': 'YES' if has_voted == 1 else 'NO',
                    'PARTY_VOTED': party if party else 'N/A',
                    'DATE': vote_date if vote_date else 'N/A',
                    'TIME': vote_time if vote_time else 'N/A'
                })
                count += 1
                
        print(f"Successfully exported all data to {OUTPUT_CSV}")
        return True, count
    except Exception as e:
        print(f"Error writing output CSV: {e}")
        return False, 0

if __name__ == "__main__":
    export_all()
