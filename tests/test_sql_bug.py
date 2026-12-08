"""Regression test for the AND/OR precedence bug in the legacy projection query.

The statement is plain ANSI SQL with `?` placeholders, so it can be exercised on an
in-memory SQLite database without SQL Server.
"""
import importlib.util
import sqlite3
from pathlib import Path

LEGACY = Path(__file__).resolve().parents[1] / "legacy_sql_pipeline" / "generate_projections.py"

BUGGY_SQL = """
    SELECT DISTINCT p.player_id
    FROM players p
    JOIN player_game_stats pgs ON p.player_id = pgs.player_id
    JOIN games g ON pgs.game_id = g.game_id
    WHERE g.home_team IN (?, ?)
    OR g.away_team IN (?, ?)
    AND p.is_active = 1
"""


def _load_sql():
    spec = importlib.util.spec_from_file_location("legacy_generate_projections", LEGACY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # must import without pyodbc / a database
    return mod.PLAYERS_FOR_GAME_SQL


def _db():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE players (player_id INT, team TEXT, is_active INT);
        CREATE TABLE games (game_id TEXT, home_team TEXT, away_team TEXT);
        CREATE TABLE player_game_stats (game_id TEXT, player_id INT);
        INSERT INTO players VALUES (1,'LAL',1),(2,'DEN',1),(3,'LAL',0),(4,'BOS',1),(5,'MIA',1);
        INSERT INTO games VALUES ('g1','LAL','BOS'),('g2','DEN','MIA');
        INSERT INTO player_game_stats VALUES ('g1',1),('g1',3),('g1',4),('g2',2),('g2',5);
    """)
    return db


def test_original_query_returns_inactive_and_wrong_team_players():
    ids = {r[0] for r in _db().execute(BUGGY_SQL, ("LAL", "DEN", "LAL", "DEN"))}
    assert 3 in ids  # inactive LAL player leaks through because OR binds looser than AND
    assert 4 in ids and 5 in ids  # opponents' players also leak through the join on games


def test_fixed_query_returns_only_active_players_on_the_two_teams():
    ids = {r[0] for r in _db().execute(_load_sql(), ("LAL", "DEN"))}
    assert ids == {1, 2}
