"""Exceptions raised by skautoresearch."""


class SpecError(ValueError):
    """An estimator specification string is not valid."""


class UnknownEstimatorError(SpecError):
    """A specification names an estimator that cannot be used here."""


class ResponseError(ValueError):
    """The LLM's response does not contain any usable blueprint."""


class NoValidBlueprintError(ValueError):
    """The search ended without a single blueprint that could be scored."""
