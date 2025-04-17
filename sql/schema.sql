-- Create database schema for Fantasy Basketball Analyzer

-- Players table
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

-- Games table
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

-- Player game stats table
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

-- Fantasy points table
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

-- Player projections table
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

-- Create indexes for better query performance
CREATE INDEX idx_player_game_stats_game_id ON player_game_stats(game_id);
CREATE INDEX idx_player_game_stats_player_id ON player_game_stats(player_id);
CREATE INDEX idx_fantasy_points_player_id ON fantasy_points(player_id);
CREATE INDEX idx_fantasy_points_game_id ON fantasy_points(game_id);
CREATE INDEX idx_player_projections_player_id ON player_projections(player_id);
CREATE INDEX idx_player_projections_date ON player_projections(projection_date); 