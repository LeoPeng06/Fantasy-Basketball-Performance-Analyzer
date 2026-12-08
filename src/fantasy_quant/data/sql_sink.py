"""Optional sink: push cached game logs / backtest predictions to any SQLAlchemy database.

Needs `pip install -e .[sql]` (and an ODBC driver for SQL Server). Nothing in the
modeling pipeline imports this module.
"""
import os


def export_frame(df, table, url=None, if_exists="replace"):
    from sqlalchemy import create_engine

    url = url or os.environ["FANTASY_DB_URL"]  # e.g. mssql+pyodbc://user:pw@host/db?driver=ODBC+Driver+17+for+SQL+Server
    engine = create_engine(url)
    df.to_sql(table, engine, if_exists=if_exists, index=False, chunksize=5000)
