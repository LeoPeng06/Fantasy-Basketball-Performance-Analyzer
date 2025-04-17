-- Azure SQL Database setup script

-- Drop existing tables if they exist (in correct order due to dependencies)
IF EXISTS (SELECT * FROM sys.tables WHERE name = 'fantasy_points')
    DROP TABLE fantasy_points;
IF EXISTS (SELECT * FROM sys.tables WHERE name = 'player_projections')
    DROP TABLE player_projections;
IF EXISTS (SELECT * FROM sys.tables WHERE name = 'player_game_stats')
    DROP TABLE player_game_stats;
IF EXISTS (SELECT * FROM sys.tables WHERE name = 'games')
    DROP TABLE games;
IF EXISTS (SELECT * FROM sys.tables WHERE name = 'players')
    DROP TABLE players;
GO

-- Players table
CREATE TABLE players (
    player_id INT PRIMARY KEY,
    name NVARCHAR(100),
    position NVARCHAR(10),
    team NVARCHAR(3),
    height FLOAT,
    weight FLOAT,
    birth_date DATE,
    created_at DATETIME2 DEFAULT GETUTCDATE()
);
GO

-- Games table
CREATE TABLE games (
    game_id NVARCHAR(20) PRIMARY KEY,
    game_date DATE,
    home_team NVARCHAR(3),
    away_team NVARCHAR(3),
    home_score INT,
    away_score INT,
    season NVARCHAR(10),
    created_at DATETIME2 DEFAULT GETUTCDATE()
);
GO

-- Player game stats table
CREATE TABLE player_game_stats (
    stat_id INT IDENTITY(1,1) PRIMARY KEY,
    game_id NVARCHAR(20),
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
    created_at DATETIME2 DEFAULT GETUTCDATE()
);
GO

-- Fantasy points table
CREATE TABLE fantasy_points (
    fantasy_id INT IDENTITY(1,1) PRIMARY KEY,
    stat_id INT,
    player_id INT,
    game_id NVARCHAR(20),
    standard_points FLOAT,
    ppr_points FLOAT,
    created_at DATETIME2 DEFAULT GETUTCDATE()
);
GO

-- Player projections table
CREATE TABLE player_projections (
    projection_id INT IDENTITY(1,1) PRIMARY KEY,
    player_id INT,
    projection_date DATE,
    projected_standard_points FLOAT,
    projected_ppr_points FLOAT,
    confidence_interval_lower FLOAT,
    confidence_interval_upper FLOAT,
    created_at DATETIME2 DEFAULT GETUTCDATE()
);
GO

-- Add foreign key constraints
ALTER TABLE player_game_stats
ADD CONSTRAINT FK_player_game_stats_game 
FOREIGN KEY (game_id) REFERENCES games(game_id);
GO

ALTER TABLE player_game_stats
ADD CONSTRAINT FK_player_game_stats_player 
FOREIGN KEY (player_id) REFERENCES players(player_id);
GO

ALTER TABLE fantasy_points
ADD CONSTRAINT FK_fantasy_points_stat 
FOREIGN KEY (stat_id) REFERENCES player_game_stats(stat_id);
GO

ALTER TABLE fantasy_points
ADD CONSTRAINT FK_fantasy_points_player 
FOREIGN KEY (player_id) REFERENCES players(player_id);
GO

ALTER TABLE fantasy_points
ADD CONSTRAINT FK_fantasy_points_game 
FOREIGN KEY (game_id) REFERENCES games(game_id);
GO

ALTER TABLE player_projections
ADD CONSTRAINT FK_player_projections_player 
FOREIGN KEY (player_id) REFERENCES players(player_id);
GO

-- Create indexes for better query performance
CREATE INDEX idx_player_game_stats_game_id ON player_game_stats(game_id);
GO

CREATE INDEX idx_player_game_stats_player_id ON player_game_stats(player_id);
GO

CREATE INDEX idx_fantasy_points_player_id ON fantasy_points(player_id);
GO

CREATE INDEX idx_fantasy_points_game_id ON fantasy_points(game_id);
GO

CREATE INDEX idx_player_projections_player_id ON player_projections(player_id);
GO

CREATE INDEX idx_player_projections_date ON player_projections(projection_date);
GO

-- Create fantasy point calculation functions
CREATE OR ALTER FUNCTION [dbo].[calculate_standard_fantasy_points](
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
CREATE OR ALTER FUNCTION [dbo].[calculate_ppr_fantasy_points](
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
CREATE OR ALTER PROCEDURE [dbo].[update_fantasy_points]
    @game_id NVARCHAR(20)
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

PRINT 'Azure SQL Database setup completed successfully!'
GO 