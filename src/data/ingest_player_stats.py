import os
import sys
from datetime import datetime
import pandas as pd
import numpy as np
from nba_api.stats.endpoints import boxscoreadvancedv2, boxscoretraditionalv2
from dotenv import load_dotenv
import pyodbc
import time
from typing import List, Dict, Any
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Load environment variables
load_dotenv()

# Database connection parameters
server = os.getenv('DB_SERVER')
database = os.getenv('DB_NAME')
username = os.getenv('DB_USER')
password = os.getenv('DB_PASSWORD')

# Create connection string
connStr = f'DRIVER={{ODBC Driver 17 for SQL Server}};SERVER={server};DATABASE={database};UID={username};PWD={password}'

def getDbConnection(maxRetries: int = 3, retryDelay: int = 5) -> pyodbc.Connection:
    """Create and return a database connection with retry logic"""
    for attempt in range(maxRetries):
        try:
            conn = pyodbc.connect(connStr)
            return conn
        except Exception as e:
            if attempt == maxRetries - 1:
                logging.error(f"Failed to connect to database after {maxRetries} attempts: {e}")
                sys.exit(1)
            logging.warning(f"Connection attempt {attempt + 1} failed, retrying in {retryDelay} seconds...")
            time.sleep(retryDelay)

def getGamesToProcess() -> List[str]:
    """Get list of games that need player stats"""
    conn = getDbConnection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT g.game_id 
            FROM games g
            LEFT JOIN player_game_stats pgs ON g.game_id = pgs.game_id
            WHERE pgs.game_id IS NULL
            ORDER BY g.game_date DESC
        """)
        games = [row[0] for row in cursor.fetchall()]
        return games
    finally:
        conn.close()

def safeGetValue(row: Dict[str, Any], column: str, default: Any = None) -> Any:
    """Safely get a value from a row, returning default if not found or empty"""
    try:
        value = row.get(column, default)
        if pd.isna(value) or value == "":
            return None
        return float(value) if value is not None else None
    except:
        return default

def insertMissingPlayers(cursor: pyodbc.Cursor, playersData: List[tuple]) -> int:
    """Insert players that don't exist in the players table"""
    if not playersData:
        return 0
        
    try:
        # First check which players already exist
        playerIds = [p[0] for p in playersData]
        placeholders = ','.join(['?' for _ in playerIds])
        cursor.execute(f"""
            SELECT player_id FROM players 
            WHERE player_id IN ({placeholders})
        """, playerIds)
        
        existingIds = {row[0] for row in cursor.fetchall()}
        newPlayers = [p for p in playersData if p[0] not in existingIds]
        
        if not newPlayers:
            return 0
            
        # Insert new players
        cursor.fast_executemany = True
        cursor.executemany("""
            INSERT INTO players (player_id, name)
            VALUES (?, ?)
        """, newPlayers)
        
        return len(newPlayers)
    except Exception as e:
        logging.error(f"Error inserting players: {e}")
        return 0

def batchInsertStats(cursor: pyodbc.Cursor, statsData: List[tuple]) -> int:
    """Insert multiple player stats records in a single batch"""
    if not statsData:
        return 0
        
    try:
        cursor.fast_executemany = True
        cursor.executemany("""
            INSERT INTO player_game_stats (
                game_id, player_id, minutes_played, points, rebounds,
                assists, steals, blocks, turnovers, field_goals_made,
                field_goals_attempted, three_pointers_made,
                three_pointers_attempted, free_throws_made,
                free_throws_attempted, plus_minus
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, statsData)
        return len(statsData)
    except Exception as e:
        logging.error(f"Error in batch insert: {e}")
        return 0

def processGameStats(gameId: str, conn: pyodbc.Connection) -> tuple:
    """Process stats for a single game"""
    cursor = conn.cursor()
    statsData = []
    playersData = []
    errorCount = 0
    
    try:
        # Get traditional stats
        traditional = boxscoretraditionalv2.BoxScoreTraditionalV2(game_id=gameId)
        traditionalDf = traditional.get_data_frames()[0]
        
        # Get advanced stats
        advanced = boxscoreadvancedv2.BoxScoreAdvancedV2(game_id=gameId)
        advancedDf = advanced.get_data_frames()[0]
        
        # Merge stats
        statsDf = pd.merge(traditionalDf, advancedDf, on='PLAYER_ID', how='outer')
        
        # First collect all players and their names
        for _, row in statsDf.iterrows():
            try:
                playerId = safeGetValue(row, 'PLAYER_ID')
                playerName = row.get('PLAYER_NAME', '')
                
                if playerId is not None and playerName:
                    playersData.append((playerId, playerName))
            except Exception as e:
                logging.error(f"Error processing player info: {e}")
                continue
        
        # Insert any missing players
        newPlayersCount = insertMissingPlayers(cursor, playersData)
        if newPlayersCount > 0:
            logging.info(f"Added {newPlayersCount} new players to the database")
            conn.commit()
        
        # Now prepare stats data
        for _, row in statsDf.iterrows():
            try:
                playerId = safeGetValue(row, 'PLAYER_ID')
                if playerId is None:
                    continue
                    
                statsTuple = (
                    gameId,
                    playerId,
                    safeGetValue(row, 'MIN'),
                    safeGetValue(row, 'PTS'),
                    safeGetValue(row, 'REB'),
                    safeGetValue(row, 'AST'),
                    safeGetValue(row, 'STL'),
                    safeGetValue(row, 'BLK'),
                    safeGetValue(row, 'TO'),
                    safeGetValue(row, 'FGM'),
                    safeGetValue(row, 'FGA'),
                    safeGetValue(row, 'FG3M'),
                    safeGetValue(row, 'FG3A'),
                    safeGetValue(row, 'FTM'),
                    safeGetValue(row, 'FTA'),
                    safeGetValue(row, 'PLUS_MINUS')
                )
                statsData.append(statsTuple)
            except Exception as e:
                logging.error(f"Error processing player {playerId} in game {gameId}: {e}")
                errorCount += 1
                continue
        
        # Perform batch insert of stats
        successCount = batchInsertStats(cursor, statsData)
        conn.commit()
        
        return successCount, errorCount
        
    except Exception as e:
        logging.error(f"Error processing game {gameId}: {e}")
        conn.rollback()
        return 0, errorCount

def ingestPlayerStats():
    """Fetch player game statistics from NBA API and store in database"""
    games = getGamesToProcess()
    logging.info(f"Found {len(games)} games to process")
    
    if not games:
        logging.info("No games to process")
        return
    
    conn = getDbConnection()
    totalSuccess = 0
    totalErrors = 0
    
    try:
        for gameId in games:
            logging.info(f"Processing game {gameId}...")
            successCount, errorCount = processGameStats(gameId, conn)
            totalSuccess += successCount
            totalErrors += errorCount
            
            logging.info(f"Game {gameId}: {successCount} players inserted, {errorCount} errors")
            time.sleep(1)  # Rate limiting
            
    except Exception as e:
        logging.error(f"Error in player stats ingestion: {e}")
        conn.rollback()
    finally:
        conn.close()
        
    logging.info(f"Ingestion complete. Total: {totalSuccess} players inserted, {totalErrors} errors")

if __name__ == "__main__":
    ingestPlayerStats() 