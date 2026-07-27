import logging
import sys

def setup_logger():
    logger = logging.getLogger("custom_logger")
    logger.setLevel(logging.INFO)

    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger

logger = setup_logger()
logger.info("Logger initialized")

