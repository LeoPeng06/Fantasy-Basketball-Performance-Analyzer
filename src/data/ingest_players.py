import os
import sys
from datetime import datetime
import pandas as pd
from nba_api.stats.static import players
from dotenv import load_dotenv
import pyodbc

# Load environment variables
load_dotenv()

# Database connection parameters
server = os.getenv('DB_SERVER')
database = os.getenv('DB_NAME')
username = os.getenv('DB_USER')
password = os.getenv('DB_PASSWORD')

# Create connection string
conn_str = f'DRIVER={{ODBC Driver 17 for SQL Server}};SERVER={server};DATABASE={database};UID={username};PWD={password}'

def get_db_connection():
    """Create and return a database connection"""
    try:
        conn = pyodbc.connect(conn_str)
        return conn
    except Exception as e:
        print(f"Error connecting to database: {e}")
        sys.exit(1)

def convert_height(height_str):
    """Convert height string (e.g., '6-7') to float (e.g., 6.7)"""
    try:
        if not height_str or height_str == '' or height_str is None:
            return None
        if '-' not in height_str:
            return None
        feet, inches = height_str.split('-')
        return float(feet) + float(inches) / 12
    except:
        return None

def ingest_players():
    """Fetch player data from NBA API and store in database"""
    try:
        # Get all players from NBA API
        print("Fetching players from NBA API...")
        all_players = players.get_players()
        print(f"Found {len(all_players)} players")
        
        # Convert to DataFrame
        df = pd.DataFrame(all_players)
        
        # Print column names for debugging
        print("Available columns:", df.columns.tolist())
        
        # Clean and prepare data
        print("Processing player data...")
        df['height'] = df['height'].apply(convert_height)
        df['weight'] = pd.to_numeric(df['weight'], errors='coerce')
        df['birth_date'] = pd.to_datetime(df['birth_date'], errors='coerce')
        
        # Connect to database
        print("Connecting to database...")
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Insert players
        print("Inserting players into database...")
        success_count = 0
        error_count = 0
        skip_count = 0
        
        for _, row in df.iterrows():
            try:
                # Get player data with safe defaults
                player_id = row.get('id')
                name = row.get('full_name', '')
                position = row.get('position', '')
                team = row.get('team', '')
                height = row.get('height')
                weight = row.get('weight')
                birth_date = row.get('birth_date')
                
                if not player_id or not name:
                    print(f"Skipping player with missing ID or name: {name}")
                    skip_count += 1
                    continue
                
                cursor.execute("""
                    INSERT INTO players (
                        player_id, name, position, team, height, weight, birth_date
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    player_id,
                    name,
                    position,
                    team,
                    height,
                    weight,
                    birth_date
                ))
                success_count += 1
                if success_count % 100 == 0:
                    print(f"Inserted {success_count} players so far...")
            except pyodbc.IntegrityError:
                # Skip if player already exists
                skip_count += 1
                continue
            except Exception as e:
                print(f"Error inserting player {row.get('full_name', 'Unknown')}: {e}")
                error_count += 1
                continue
        
        # Commit changes
        conn.commit()
        print(f"Successfully ingested {success_count} players")
        print(f"Skipped {skip_count} players (already exist or missing data)")
        print(f"Failed to insert {error_count} players")
        
    except Exception as e:
        print(f"Error ingesting players: {e}")
        if 'conn' in locals():
            conn.rollback()
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    ingest_players() 