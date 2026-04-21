"""
SEC Filing Downloader
=====================
Downloads 10-K filings from SEC EDGAR for specified companies.
Uses sec-edgar-downloader for reliable access to the EDGAR FULL-TEXT
filing system.

SEC requires a User-Agent header identifying the requester.
Set this in config/settings.yaml under edgar.user_agent.
"""

import os
import yaml
from pathlib import Path
from loguru import logger


def load_config(config_path: str = "config/settings.yaml") -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def download_filings(config_path: str = "config/settings.yaml",
                     output_dir: str = "data/filings") -> list[dict]:
    """
    Download SEC 10-K filings for all configured companies.
    
    Returns list of dicts with:
        - ticker: str
        - company_name: str
        - filing_type: str
        - filepath: str
    """
    config = load_config(config_path)
    edgar_config = config["edgar"]
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        from sec_edgar_downloader import Downloader
    except ImportError:
        logger.error("sec-edgar-downloader not installed. Run: pip install sec-edgar-downloader")
        raise
    
    dl = Downloader(
        company_name=edgar_config["user_agent"].split()[0],
        email_address=edgar_config["user_agent"].split()[-1],
        download_folder=output_dir
    )
    
    downloaded = []
    
    for company in edgar_config["companies"]:
        ticker = company["ticker"]
        name = company["name"]
        num = company.get("num_filings", 3)
        
        for filing_type in company["filing_types"]:
            logger.info(f"Downloading {num} {filing_type} filings for {ticker} ({name})...")
            
            try:
                dl.get(filing_type, ticker, limit=num)
                
                # Find downloaded files
                ticker_dir = Path(output_dir) / "sec-edgar-filings" / ticker / filing_type
                if ticker_dir.exists():
                    for filing_dir in sorted(ticker_dir.iterdir()):
                        if filing_dir.is_dir():
                            # Find the main filing document
                            for f in filing_dir.iterdir():
                                if f.suffix in ('.htm', '.html', '.txt'):
                                    downloaded.append({
                                        "ticker": ticker,
                                        "company_name": name,
                                        "filing_type": filing_type,
                                        "filepath": str(f),
                                        "filing_dir": str(filing_dir),
                                    })
                                    logger.info(f"  Found: {f.name}")
                                    break
                
            except Exception as e:
                logger.error(f"Failed to download {filing_type} for {ticker}: {e}")
                continue
    
    logger.info(f"Downloaded {len(downloaded)} filings total")
    return downloaded


if __name__ == "__main__":
    download_filings()
