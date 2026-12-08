import os
import sys
from datetime import datetime, timedelta
import logging

try:  # optional SQL sink: the modeling pipeline in src/fantasy_quant never imports this
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv():
        return False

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

# Players on either team of an upcoming game. The OR is parenthesised: the original
# `home IN (...) OR away IN (...) AND is_active = 1` bound AND tighter than OR, so it
# returned every player in any game involving either team, active or not.
PLAYERS_FOR_GAME_SQL = """
    SELECT p.player_id
    FROM players p
    WHERE p.team IN (?, ?)
    AND p.is_active = 1
"""

def getDbConnection():
    """Create and return a database connection"""
    import pyodbc
    try:
        conn = pyodbc.connect(connStr)
        return conn
    except Exception as e:
        logging.error(f"Error connecting to database: {e}")
        sys.exit(1)

def generateProjections():
    """Generate fantasy point projections for upcoming games"""
    try:
        # Connect to database
        conn = getDbConnection()
        cursor = conn.cursor()
        
        # Get upcoming games
        cursor.execute("""
            SELECT 
                g.game_id,
                g.game_date,
                g.home_team,
                g.away_team
            FROM games g
            WHERE g.game_date >= GETDATE()
            ORDER BY g.game_date ASC
        """)
        
        upcomingGames = cursor.fetchall()
        
        if not upcomingGames:
            logging.info("No upcoming games found")
            return
            
        logging.info(f"Found {len(upcomingGames)} upcoming games")
        
        # Process each game
        successCount = 0
        errorCount = 0
        
        for game in upcomingGames:
            try:
                gameId = game.game_id
                gameDate = game.game_date
                homeTeam = game.home_team
                awayTeam = game.away_team
                
                # Get players from both teams
                cursor.execute(PLAYERS_FOR_GAME_SQL, (homeTeam, awayTeam))
                
                playerIds = [row[0] for row in cursor.fetchall()]
                
                if not playerIds:
                    logging.warning(f"No players found for game {gameId}")
                    continue
                
                # Get recent performance for each player
                for playerId in playerIds:
                    try:
                        # Get last 10 games
                        cursor.execute("""
                            SELECT TOP 10
                                pgs.fantasy_points
                            FROM player_game_stats pgs
                            JOIN games g ON pgs.game_id = g.game_id
                            WHERE pgs.player_id = ?
                            AND g.game_date < ?
                            ORDER BY g.game_date DESC
                        """, (playerId, gameDate))
                        
                        recentPoints = [row[0] for row in cursor.fetchall()]
                        
                        if not recentPoints:
                            continue
                        
                        # Calculate projection (simple average)
                        projection = sum(recentPoints) / len(recentPoints)
                        
                        # Insert projection
                        cursor.execute("""
                            INSERT INTO player_projections (
                                player_id,
                                game_id,
                                projected_fantasy_points
                            ) VALUES (?, ?, ?)
                        """, (
                            playerId,
                            gameId,
                            projection
                        ))
                        
                        successCount += 1
                        
                    except Exception as e:
                        logging.error(f"Error processing player {playerId}: {e}")
                        errorCount += 1
                        continue
                
                if successCount % 10 == 0:
                    logging.info(f"Processed {successCount} projections...")
                
            except Exception as e:
                logging.error(f"Error processing game {gameId}: {e}")
                errorCount += 1
                continue
        
        # Commit changes
        conn.commit()
        logging.info(f"Successfully generated {successCount} projections")
        logging.info(f"Failed to generate {errorCount} projections")
        
    except Exception as e:
        logging.error(f"Error in projection generation: {e}")
        if 'conn' in locals():
            conn.rollback()
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    generateProjections() 