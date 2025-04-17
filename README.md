# Fantasy Basketball Performance Analyzer

A comprehensive tool for analyzing NBA player performance and projecting fantasy basketball points.

## Features

- NBA play-by-play and weekly player stats ingestion into SQL database
- Fantasy point calculations (PPR and standard scoring)
- Rolling averages computation by player
- Next-week point projections using exponential smoothing
- Interactive Power BI dashboard with filtering capabilities

## Project Structure

```
├── data/                  # Data storage directory
├── sql/                   # SQL scripts for data processing
│   ├── schema.sql        # Database schema
│   ├── ingestion.sql     # Data ingestion procedures
│   └── calculations.sql  # Fantasy point calculations
├── python/               # Python analysis scripts
│   ├── data_ingestion.py # Data ingestion script
│   └── projections.py    # Point projection model
├── powerbi/             # Power BI dashboard files
└── requirements.txt     # Python dependencies
```

## Setup

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set up SQL Server database using the schema in `sql/schema.sql`

3. Configure data ingestion:
   - Update `config.py` with your NBA API credentials
   - Run `python/python/data_ingestion.py` to fetch data

4. Open the Power BI template in `powerbi/` to view the dashboard

## Usage

1. Data Ingestion:
   - Run the data ingestion script to fetch latest NBA stats
   - Data will be automatically processed and stored in SQL

2. Analysis:
   - View current fantasy points and trends in Power BI
   - Filter by position, team matchups
   - Compare projections vs actual performance

## Contributing

Feel free to submit issues and enhancement requests!

## License

MIT License
 
