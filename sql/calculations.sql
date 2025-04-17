-- Fantasy point calculation functions and procedures

-- Function to calculate standard fantasy points
CREATE OR ALTER FUNCTION calculate_standard_fantasy_points(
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
END;

-- Function to calculate PPR fantasy points
CREATE OR ALTER FUNCTION calculate_ppr_fantasy_points(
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
END;

-- Procedure to update fantasy points for new game stats
CREATE OR ALTER PROCEDURE update_fantasy_points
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
END;

-- View for player rolling averages (last 10 games)
CREATE OR ALTER VIEW player_rolling_averages AS
WITH recent_games AS (
    SELECT 
        fp.player_id,
        p.name,
        p.position,
        p.team,
        fp.game_id,
        g.game_date,
        fp.standard_points,
        fp.ppr_points,
        ROW_NUMBER() OVER (
            PARTITION BY fp.player_id 
            ORDER BY g.game_date DESC
        ) as game_number
    FROM fantasy_points fp
    JOIN players p ON fp.player_id = p.player_id
    JOIN games g ON fp.game_id = g.game_id
)
SELECT 
    player_id,
    name,
    position,
    team,
    AVG(standard_points) as avg_standard_points,
    AVG(ppr_points) as avg_ppr_points,
    MIN(standard_points) as min_standard_points,
    MAX(standard_points) as max_standard_points,
    MIN(ppr_points) as min_ppr_points,
    MAX(ppr_points) as max_ppr_points,
    COUNT(*) as games_played
FROM recent_games
WHERE game_number <= 10
GROUP BY player_id, name, position, team;

-- View for player season totals
CREATE OR ALTER VIEW player_season_totals AS
SELECT 
    fp.player_id,
    p.name,
    p.position,
    p.team,
    g.season,
    COUNT(DISTINCT fp.game_id) as games_played,
    SUM(fp.standard_points) as total_standard_points,
    SUM(fp.ppr_points) as total_ppr_points,
    AVG(fp.standard_points) as avg_standard_points,
    AVG(fp.ppr_points) as avg_ppr_points
FROM fantasy_points fp
JOIN players p ON fp.player_id = p.player_id
JOIN games g ON fp.game_id = g.game_id
GROUP BY fp.player_id, p.name, p.position, p.team, g.season; 