"""Shared pytest fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture
def positive_review() -> str:
    return (
        "I absolutely love this laptop. The screen is gorgeous and the "
        "battery life is excellent. Support was friendly and helpful."
    )


@pytest.fixture
def negative_review() -> str:
    return (
        "This laptop is terrible. It crashes constantly and the battery "
        "drains fast. Support was rude and never resolved my problem."
    )


@pytest.fixture
def article() -> str:
    return (
        "Renewable energy adoption is accelerating worldwide. Solar power "
        "capacity has grown rapidly as costs continue to fall. Wind farms "
        "now supply a significant share of electricity in many countries. "
        "Governments are investing heavily in clean energy infrastructure. "
        "Analysts expect solar and wind to dominate new power generation."
    )
