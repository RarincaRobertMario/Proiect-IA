"""
    A logger that automatically puts the time, level, message, class / file.
        - RRM
"""

import logging
import os
import inspect
from enum import Enum

class LogLevel(Enum):
    """
        Enumeration of logging levels.
    """
    DEBUG = -1
    INFO = 0
    WARNING = 1
    ERROR = 2

# Why do Python function have 3 billion arguments? Have they never taken a software engineering class?
# Format: <time> [<level>] <message>
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",)

APP_LOGGER_NAME = "IA"

def get_context_logger() -> logging.Logger:
    """
        Returns a standard logger.

        Returns:
            logging.Logger: A logger associated with the APP_LOGER_NAME, creating it if necessary.
    """
    return logging.getLogger(APP_LOGGER_NAME)


def log_with_context(message: str, level: LogLevel = LogLevel.ERROR) -> None:
    """
        Logs a message prefixed automatically with the caller's filename, class, and function name.

        Args:
            message (str)       : The log message.
            level   (LogLevel)  : The logging level.
    """
    # Go back in the stack to find the actual calling method (skipping this helper function).
    frame = inspect.currentframe().f_back

    # Extract filename.
    filename = os.path.basename(frame.f_code.co_filename)

    # Extract function name.
    func_name = frame.f_code.co_name

    # Try to extract class name if 'self' or 'cls' exists in the caller's local scope.
    class_name = ""
    if "self" in frame.f_locals:
        class_name = frame.f_locals["self"].__class__.__name__ + "."
    elif "cls" in frame.f_locals:
        class_name = frame.f_locals["cls"].__name__ + "."

    # Format the context prefix.
    prefix = f"[{filename} - {class_name}{func_name}]"
    full_message = f"{prefix} {message}"

    logger = get_context_logger()

    if level == LogLevel.INFO:
        logger.info(full_message)
    elif level == LogLevel.WARNING:
        logger.warning(full_message)
    elif level == LogLevel.DEBUG:
        logger.debug(full_message)
    else:
        logger.error(full_message)