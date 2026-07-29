import pandas as pd
from pathlib import Path
# from src.utils.config import load_params
import logging
# import src.utils.logger 


logger = logging.getLogger(__name__)

class DataIngestion:
    "responsible for loading the raw dataset"

    def __init__(self, params):
        self.params = params
        self.data_path = Path(self.params["data"]["raw_data_path"])

    def run(self) -> pd.DataFrame:
        "used to load the raw dataset in pd.DataFrame form"

        logger.info("Starting Data Ingestion")
        if not self.data_path.exists():
            logger.error("Dataset not found")
            raise FileNotFoundError(
                f"Dataset not found: {self.data_path}"
            )
        
        df = pd.read_csv(self.data_path)
        logger.info(f"Dataset loaded successfully. Shape: {df.shape}")
        return df