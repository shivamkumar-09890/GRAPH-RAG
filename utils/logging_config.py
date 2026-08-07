import logging
import logging.config
from pathlib import Path


# Directory containing this file (logging_config.py)
BASE_DIR = Path(__file__).resolve().parent

# Log file will always be:
# <directory_of_logging_config.py>/logs/app.log
DEFAULT_LOG_FILE = BASE_DIR / "logs" / "app.log"


def setup_logging(
    log_file: Path | str = DEFAULT_LOG_FILE,
    log_level: int = logging.INFO,
    console_level: int = logging.INFO,
    max_bytes: int = 5 * 1024 * 1024,  # 5 MB
    backup_count: int = 5,
):
    """
    Configure application-wide logging.

    Call this ONCE at application startup (e.g., in main.py).
    """

    log_file = Path(log_file)

    # Create logs directory if it doesn't exist
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging_config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "default": {
                "format": (
                    "[%(asctime)s] "
                    "%(levelname)-8s "
                    "[%(name)s:%(lineno)d] "
                    "%(message)s"
                ),
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": console_level,
                "formatter": "default",
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "filename": str(log_file),
                "mode": "a",
                "maxBytes": max_bytes,
                "backupCount": backup_count,
                "encoding": "utf-8",
                "level": log_level,
                "formatter": "default",
            },
        },
        "root": {
            "handlers": ["console", "file"],
            "level": min(log_level, console_level),
        },
    }

    logging.config.dictConfig(logging_config)

    # Optional startup message
    logging.getLogger(__name__).info("Logging initialized. Log file: %s", log_file)