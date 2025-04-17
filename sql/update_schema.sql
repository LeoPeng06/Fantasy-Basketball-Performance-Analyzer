-- Update the players table to make most fields nullable
ALTER TABLE players
ALTER COLUMN position NVARCHAR(10) NULL;

ALTER TABLE players
ALTER COLUMN team NVARCHAR(3) NULL;

ALTER TABLE players
ALTER COLUMN height FLOAT NULL;

ALTER TABLE players
ALTER COLUMN weight FLOAT NULL;

ALTER TABLE players
ALTER COLUMN birth_date DATE NULL;

PRINT 'Schema updated successfully!'
GO 