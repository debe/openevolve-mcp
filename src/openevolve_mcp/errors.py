"""Exception hierarchy for openevolve-mcp tool errors."""
from __future__ import annotations


class MCPToolError(Exception):
    """Base class for all openevolve-mcp tool errors."""


class UnknownSessionError(MCPToolError):
    """Raised when a session_id is not known to the server."""


class SessionConfigError(MCPToolError):
    """Invalid or conflicting session configuration."""


class FeatureDimensionMismatch(MCPToolError):
    """Committed metrics do not cover configured feature dimensions."""


class ResumeMismatchError(MCPToolError):
    """Saved session config conflicts with current resume arguments."""


class UnknownProgramError(MCPToolError):
    """Program id not found in the session database."""
