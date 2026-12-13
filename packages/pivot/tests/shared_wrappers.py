# Both the in-process identity tests and the installed CLI tests execute this library source.
# The decorator adds 1000, so substituting the wrapped function changes the result from 1009 to 9.
# Holder's static method keeps one wrapper; ReboundHolder's gives a fresh bound wrapper per read.
LIBRARY_SOURCE = """\
import functools

import wrapt


@wrapt.decorator
def add_thousand(wrapped, instance, args, kwargs):
    return wrapped(*args, **kwargs) + 1000


@add_thousand
def lsquare(x):
    return x * x


def _plus_thousand(func):
    @functools.wraps(func)
    def inner(*args, **kwargs):
        return func(*args, **kwargs) + 1000

    return inner


@_plus_thousand
def psquare(x):
    return x * x


def plain_square(x):
    return x * x


def runtime():
    return add_thousand(plain_square)


class Holder:
    @staticmethod
    @add_thousand
    def static_square(x):
        return x * x


class ReboundHolder:
    @add_thousand
    @staticmethod
    def static_square(x):
        return x * x
"""
