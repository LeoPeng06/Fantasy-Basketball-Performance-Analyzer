import os
import sys
from datetime import datetime
import logging
from ingest_players_new import ingestPlayers
from ingest_games import ingestGames
from ingest_player_stats import ingestPlayerStats
from calculate_fantasy_points import calculateFantasyPoints
from generate_projections import generateProjections

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def runDailyUpdate():
    """Run all data ingestion and calculation scripts"""
    try:
        # Step 1: Update player data
        logging.info("Starting player data update...")
        ingestPlayers()
        
        # Step 2: Update game data
        logging.info("Starting game data update...")
        ingestGames()
        
        # Step 3: Update player statistics
        logging.info("Starting player statistics update...")
        ingestPlayerStats()
        
        # Step 4: Calculate fantasy points
        logging.info("Starting fantasy points calculation...")
        calculateFantasyPoints()
        
        # Step 5: Generate projections
        logging.info("Starting projections generation...")
        generateProjections()
        
        logging.info("Daily update completed successfully")
        
    except Exception as e:
        logging.error(f"Error in daily update: {e}")
        sys.exit(1)

if __name__ == "__main__":
    runDailyUpdate() 