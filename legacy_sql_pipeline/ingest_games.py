import os
import sys
from datetime import datetime, timedelta
import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder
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

def getCurrentSeason():
    """Get the current NBA season"""
    today = datetime.now()
    
    # NBA season starts in October
    if today.month >= 10:
        return today.year
    
    return today.year - 1

def extractTeams(matchup: str) -> tuple:
    """Extract home and away teams from matchup string"""
    try:
        # Handle home game format (Team vs Opponent)
        if ' vs ' in matchup:
            teams = matchup.split(' vs ')
            homeTeam = teams[0].strip()
            awayTeam = teams[1].strip()
            return homeTeam, awayTeam
        
        # Handle away game format (Team @ Opponent)
        elif ' @ ' in matchup:
            teams = matchup.split(' @ ')
            awayTeam = teams[0].strip()
            homeTeam = teams[1].strip()
            return homeTeam, awayTeam
        
        # Unknown format
        else:
            logging.error(f"Unknown matchup format: {matchup}")
            return None, None
            
    except Exception as e:
        logging.error(f"Error extracting teams from matchup {matchup}: {e}")
        return None, None

def ingestGames():
    """Fetch game data from NBA API and store in database"""
    try:
        # Get current season
        currentSeason = getCurrentSeason()
        seasonString = f"{currentSeason}-{str(currentSeason+1)[-2:]}"
        logging.info(f"Processing games for season {currentSeason}")
        
        # Get games from NBA API
        gamefinder = leaguegamefinder.LeagueGameFinder(
            season_nullable=seasonString
        )
        gamesDf = gamefinder.get_data_frames()[0]
        
        if gamesDf.empty:
            logging.error("No games found in API response")
            return
            
        logging.info(f"Found {len(gamesDf)} games")
        
        # Connect to database
        conn = getDbConnection()
        cursor = conn.cursor()
        
        # Process each game
        successCount = 0
        skipCount = 0
        errorCount = 0
        
        for _, game in gamesDf.iterrows():
            try:
                # Extract game details
                gameId = game['GAME_ID']
                gameDate = pd.to_datetime(game['GAME_DATE']).strftime('%Y-%m-%d')
                matchup = game['MATCHUP']
                
                # Extract teams from matchup
                homeTeam, awayTeam = extractTeams(matchup)
                
                if homeTeam is None or awayTeam is None:
                    logging.error(f"Could not extract teams from matchup: {matchup}")
                    errorCount += 1
                    continue
                
                # Check if game already exists
                cursor.execute("""
                    SELECT game_id 
                    FROM games 
                    WHERE game_id = ?
                """, gameId)
                
                if cursor.fetchone():
                    skipCount += 1
                    continue
                
                # Insert game
                cursor.execute("""
                    INSERT INTO games (
                        game_id, 
                        game_date, 
                        home_team, 
                        away_team
                    ) VALUES (?, ?, ?, ?)
                """, (
                    gameId, 
                    gameDate, 
                    homeTeam, 
                    awayTeam
                ))
                
                successCount += 1
                
                if successCount % 10 == 0:
                    logging.info(f"Processed {successCount} games...")
                
            except Exception as e:
                logging.error(f"Error processing game {gameId}: {e}")
                errorCount += 1
                continue
        
        # Commit changes
        conn.commit()
        logging.info(f"Successfully inserted {successCount} games")
        logging.info(f"Skipped {skipCount} existing games")
        logging.info(f"Failed to process {errorCount} games")
        
    except Exception as e:
        logging.error(f"Error in game ingestion: {e}")
        if 'conn' in locals():
            conn.rollback()
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    ingestGames() 