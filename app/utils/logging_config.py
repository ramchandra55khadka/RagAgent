
import logging
import inspect
from pathlib import Path
from logging.handlers import RotatingFileHandler
from app.config import LOG_LEVEL, LOG_PATH, ERROR_LOG_PATH

# Ensure log directory exists
Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
Path(ERROR_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)

# File rotation settings (5 MB per file, keep 5 backups)
MAX_BYTES = 5 * 1024 * 1024  # 5 MB
BACKUP_COUNT = 5

# Handlers
console_handler = logging.StreamHandler()
console_handler.setLevel(LOG_LEVEL)
console_formatter = logging.Formatter(
    "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"
)
console_handler.setFormatter(console_formatter)

file_handler = RotatingFileHandler(LOG_PATH, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT)
file_handler.setLevel(LOG_LEVEL)
file_handler.setFormatter(console_formatter)

error_file_handler = RotatingFileHandler(ERROR_LOG_PATH, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT)
error_file_handler.setLevel(logging.ERROR)
error_file_handler.setFormatter(console_formatter)

# Configure root logger
logging.basicConfig(
    level=LOG_LEVEL,
    handlers=[console_handler, file_handler, error_file_handler]
)

# Cache for loggers
_loggers = {}

def get_logger(name: str) -> logging.Logger:
    """Return a logger with the given name, caching it for reuse."""
    if name not in _loggers:
        _loggers[name] = logging.getLogger(name)
    return _loggers[name]

class ModuleLogger:
    """Automatically provide a logger for the calling module."""
    def __getattr__(self, attr):
        frame = inspect.stack()[1]
        module = inspect.getmodule(frame[0])
        module_name = module.__name__ if module else "unknown"
        logger = get_logger(module_name)
        return getattr(logger, attr)

# Convenience: import `logger` in any module
logger = ModuleLogger()
