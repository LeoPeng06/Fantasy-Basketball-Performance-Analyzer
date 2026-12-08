import os
import sys
from datetime import datetime
import pandas as pd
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

def calculateFantasyPoints():
    """Calculate fantasy points for all player game stats"""
    try:
        # Connect to database
        conn = getDbConnection()
        cursor = conn.cursor()
        
        # Get all player game stats without fantasy points
        cursor.execute("""
            SELECT 
                pgs.player_game_stat_id,
                pgs.player_id,
                pgs.game_id,
                pgs.points,
                pgs.rebounds,
                pgs.assists,
                pgs.steals,
                pgs.blocks,
                pgs.turnovers,
                pgs.field_goals_made,
                pgs.field_goals_attempted,
                pgs.three_pointers_made,
                pgs.three_pointers_attempted,
                pgs.free_throws_made,
                pgs.free_throws_attempted
            FROM player_game_stats pgs
            WHERE pgs.fantasy_points IS NULL
        """)
        
        # Convert to DataFrame
        statsDf = pd.DataFrame.from_records(
            cursor.fetchall(),
            columns=[
                'player_game_stat_id', 'player_id', 'game_id',
                'points', 'rebounds', 'assists', 'steals', 'blocks',
                'turnovers', 'field_goals_made', 'field_goals_attempted',
                'three_pointers_made', 'three_pointers_attempted',
                'free_throws_made', 'free_throws_attempted'
            ]
        )
        
        if statsDf.empty:
            logging.info("No new stats to process")
            return
            
        logging.info(f"Processing {len(statsDf)} player game stats")
        
        # Calculate fantasy points
        statsDf['fantasy_points'] = (
            statsDf['points'] * 1.0 +
            statsDf['rebounds'] * 1.2 +
            statsDf['assists'] * 1.5 +
            statsDf['steals'] * 3.0 +
            statsDf['blocks'] * 3.0 -
            statsDf['turnovers'] * 1.0 +
            (statsDf['field_goals_made'] - statsDf['field_goals_attempted']) * 0.5 +
            (statsDf['three_pointers_made'] - statsDf['three_pointers_attempted']) * 0.5 +
            (statsDf['free_throws_made'] - statsDf['free_throws_attempted']) * 0.5
        )
        
        # Update database
        successCount = 0
        errorCount = 0
        
        for _, row in statsDf.iterrows():
            try:
                cursor.execute("""
                    UPDATE player_game_stats 
                    SET fantasy_points = ? 
                    WHERE player_game_stat_id = ?
                """, (
                    row['fantasy_points'],
                    row['player_game_stat_id']
                ))
                
                successCount += 1
                
                if successCount % 100 == 0:
                    logging.info(f"Processed {successCount} stats...")
                
            except Exception as e:
                logging.error(f"Error updating stat {row['player_game_stat_id']}: {e}")
                errorCount += 1
                continue
        
        # Commit changes
        conn.commit()
        logging.info(f"Successfully updated {successCount} stats")
        logging.info(f"Failed to update {errorCount} stats")
        
    except Exception as e:
        logging.error(f"Error in fantasy points calculation: {e}")
        if 'conn' in locals():
            conn.rollback()
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    calculateFantasyPoints() 