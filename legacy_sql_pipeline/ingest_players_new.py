import os
import sys
from datetime import datetime
import pandas as pd
from nba_api.stats.endpoints import commonallplayers
from dotenv import load_dotenv
import pyodbc
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Load environment variables
load_dotenv()

# Database connection parameters
server = os.getenv('DB_SERVER')
database = os.getenv('DB_NAME')
username = os.getenv('DB_USER')
password = os.getenv('DB_PASSWORD')

# Create connection string
connStr = (
    f'DRIVER={{ODBC Driver 17 for SQL Server}};'
    f'SERVER={server};'
    f'DATABASE={database};'
    f'UID={username};'
    f'PWD={password}'
)

def getDbConnection():
    """Create and return a database connection"""
    try:
        conn = pyodbc.connect(connStr)
        return conn
    except Exception as e:
        logging.error(f"Error connecting to database: {e}")
        sys.exit(1)

def ingestPlayers():
    """Fetch player data from NBA API and store in database"""
    try:
        # Get all players from NBA API
        allPlayers = commonallplayers.CommonAllPlayers()
        playersDf = allPlayers.get_data_frames()[0]
        
        if playersDf.empty:
            logging.error("No players found in API response")
            return
            
        logging.info(f"Found {len(playersDf)} players")
        
        # Connect to database
        conn = getDbConnection()
        cursor = conn.cursor()
        
        # Process each player
        successCount = 0
        skipCount = 0
        errorCount = 0
        
        for _, player in playersDf.iterrows():
            try:
                # Extract player details
                playerId = player['PERSON_ID']
                playerName = player['DISPLAY_FIRST_LAST']
                isActive = player['IS_ACTIVE']
                
                # Check if player already exists
                cursor.execute("""
                    SELECT player_id 
                    FROM players 
                    WHERE player_id = ?
                """, playerId)
                
                if cursor.fetchone():
                    skipCount += 1
                    continue
                
                # Insert player
                cursor.execute("""
                    INSERT INTO players (
                        player_id, 
                        player_name, 
                        is_active
                    ) VALUES (?, ?, ?)
                """, (
                    playerId, 
                    playerName, 
                    isActive
                ))
                
                successCount += 1
                
                if successCount % 50 == 0:
                    logging.info(f"Processed {successCount} players...")
                
            except Exception as e:
                logging.error(f"Error processing player {playerId}: {e}")
                errorCount += 1
                continue
        
        # Commit changes
        conn.commit()
        logging.info(f"Successfully inserted {successCount} players")
        logging.info(f"Skipped {skipCount} existing players")
        logging.info(f"Failed to process {errorCount} players")
        
    except Exception as e:
        logging.error(f"Error in player ingestion: {e}")
        if 'conn' in locals():
            conn.rollback()
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    ingestPlayers() 