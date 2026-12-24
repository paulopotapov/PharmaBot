"""Telemetry to model inputs. Training and serving both call this package and nothing else,
so a model never meets features that were computed differently from the ones it learned on."""
