-- Create the database if it doesn't exist
IF NOT EXISTS (SELECT * FROM sys.databases WHERE name = 'fantasy_basketball')
BEGIN
    CREATE DATABASE fantasy_basketball;
END
GO

USE fantasy_basketball;
GO

-- Create schema if it doesn't exist
IF NOT EXISTS (SELECT * FROM sys.schemas WHERE name = 'dbo')
BEGIN
    EXEC('CREATE SCHEMA dbo')
END
GO

-- Players table
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'players')
BEGIN
    CREATE TABLE players (
        player_id INT PRIMARY KEY,
        name VARCHAR(100),
        position VARCHAR(10),
        team VARCHAR(3),
        height FLOAT,
        weight FLOAT,
        birth_date DATE,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
END
GO

-- Games table
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'games')
BEGIN
    CREATE TABLE games (
        game_id VARCHAR(20) PRIMARY KEY,
        game_date DATE,
        home_team VARCHAR(3),
        away_team VARCHAR(3),
        home_score INT,
        away_score INT,
        season VARCHAR(10),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
END
GO

-- Player game stats table
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'player_game_stats')
BEGIN
    CREATE TABLE player_game_stats (
        stat_id INT IDENTITY(1,1) PRIMARY KEY,
        game_id VARCHAR(20),
        player_id INT,
        minutes_played INT,
        points INT,
        rebounds INT,
        assists INT,
        steals INT,
        blocks INT,
        turnovers INT,
        field_goals_made INT,
        field_goals_attempted INT,
        three_pointers_made INT,
        three_pointers_attempted INT,
        free_throws_made INT,
        free_throws_attempted INT,
        plus_minus INT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (game_id) REFERENCES games(game_id),
        FOREIGN KEY (player_id) REFERENCES players(player_id)
    );
END
GO

-- Fantasy points table
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'fantasy_points')
BEGIN
    CREATE TABLE fantasy_points (
        fantasy_id INT IDENTITY(1,1) PRIMARY KEY,
        stat_id INT,
        player_id INT,
        game_id VARCHAR(20),
        standard_points FLOAT,
        ppr_points FLOAT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (stat_id) REFERENCES player_game_stats(stat_id),
        FOREIGN KEY (player_id) REFERENCES players(player_id),
        FOREIGN KEY (game_id) REFERENCES games(game_id)
    );
END
GO

-- Player projections table
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'player_projections')
BEGIN
    CREATE TABLE player_projections (
        projection_id INT IDENTITY(1,1) PRIMARY KEY,
        player_id INT,
        projection_date DATE,
        projected_standard_points FLOAT,
        projected_ppr_points FLOAT,
        confidence_interval_lower FLOAT,
        confidence_interval_upper FLOAT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (player_id) REFERENCES players(player_id)
    );
END
GO

-- Create indexes for better query performance
IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_player_game_stats_game_id')
BEGIN
    CREATE INDEX idx_player_game_stats_game_id ON player_game_stats(game_id);
END
GO

IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_player_game_stats_player_id')
BEGIN
    CREATE INDEX idx_player_game_stats_player_id ON player_game_stats(player_id);
END
GO

IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_fantasy_points_player_id')
BEGIN
    CREATE INDEX idx_fantasy_points_player_id ON fantasy_points(player_id);
END
GO

IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_fantasy_points_game_id')
BEGIN
    CREATE INDEX idx_fantasy_points_game_id ON fantasy_points(game_id);
END
GO

IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_player_projections_player_id')
BEGIN
    CREATE INDEX idx_player_projections_player_id ON player_projections(player_id);
END
GO

IF NOT EXISTS (SELECT * FROM sys.indexes WHERE name = 'idx_player_projections_date')
BEGIN
    CREATE INDEX idx_player_projections_date ON player_projections(projection_date);
END
GO

-- Create fantasy point calculation functions
IF EXISTS (SELECT * FROM sys.objects WHERE object_id = OBJECT_ID(N'[dbo].[calculate_standard_fantasy_points]') AND type in (N'FN', N'IF', N'TF', N'FS', N'FT'))
BEGIN
    DROP FUNCTION [dbo].[calculate_standard_fantasy_points]
END
GO

CREATE FUNCTION [dbo].[calculate_standard_fantasy_points](
    @points INT,
    @rebounds INT,
    @assists INT,
    @steals INT,
    @blocks INT,
    @turnovers INT
)
RETURNS FLOAT
AS
BEGIN
    RETURN (
        @points * 1.0 +
        @rebounds * 1.2 +
        @assists * 1.5 +
        @steals * 3.0 +
        @blocks * 3.0 -
        @turnovers * 1.0
    )
END
GO

-- Create PPR fantasy points calculation function
IF EXISTS (SELECT * FROM sys.objects WHERE object_id = OBJECT_ID(N'[dbo].[calculate_ppr_fantasy_points]') AND type in (N'FN', N'IF', N'TF', N'FS', N'FT'))
BEGIN
    DROP FUNCTION [dbo].[calculate_ppr_fantasy_points]
END
GO

CREATE FUNCTION [dbo].[calculate_ppr_fantasy_points](
    @points INT,
    @rebounds INT,
    @assists INT,
    @steals INT,
    @blocks INT,
    @turnovers INT
)
RETURNS FLOAT
AS
BEGIN
    RETURN (
        @points * 1.0 +
        @rebounds * 1.5 +
        @assists * 2.0 +
        @steals * 3.0 +
        @blocks * 3.0 -
        @turnovers * 1.0
    )
END
GO

-- Create stored procedure for updating fantasy points
IF EXISTS (SELECT * FROM sys.objects WHERE object_id = OBJECT_ID(N'[dbo].[update_fantasy_points]') AND type in (N'P', N'PC'))
BEGIN
    DROP PROCEDURE [dbo].[update_fantasy_points]
END
GO

CREATE PROCEDURE [dbo].[update_fantasy_points]
    @game_id VARCHAR(20)
AS
BEGIN
    INSERT INTO fantasy_points (
        stat_id,
        player_id,
        game_id,
        standard_points,
        ppr_points
    )
    SELECT 
        pgs.stat_id,
        pgs.player_id,
        pgs.game_id,
        dbo.calculate_standard_fantasy_points(
            pgs.points,
            pgs.rebounds,
            pgs.assists,
            pgs.steals,
            pgs.blocks,
            pgs.turnovers
        ) as standard_points,
        dbo.calculate_ppr_fantasy_points(
            pgs.points,
            pgs.rebounds,
            pgs.assists,
            pgs.steals,
            pgs.blocks,
            pgs.turnovers
        ) as ppr_points
    FROM player_game_stats pgs
    WHERE pgs.game_id = @game_id
    AND NOT EXISTS (
        SELECT 1 FROM fantasy_points fp
        WHERE fp.stat_id = pgs.stat_id
    );
END
GO

PRINT 'Database setup completed successfully!'
GO 