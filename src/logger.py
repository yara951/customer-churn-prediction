import logging

from src.config import (
    LOGS_DIR,
    LOG_FILE_PATH,
)


def get_logger(name: str) -> logging.Logger:

    logger = logging.getLogger(name)

    logger.setLevel(logging.INFO)

    LOGS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not logger.handlers:

        # Create formatter
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # Create console handler
        console_handler = logging.StreamHandler()

        console_handler.setFormatter(formatter)

        # Create file handler
        file_handler = logging.FileHandler(
            LOG_FILE_PATH,
            encoding="utf-8",
        )

        file_handler.setFormatter(formatter)

        # Attach handlers to logger
        logger.addHandler(console_handler)

        logger.addHandler(file_handler)

    logger.propagate = False

    return logger