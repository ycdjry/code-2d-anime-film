"""Animals from the kit. A kind that is not there yet: take the nearest one and change its numbers, dict(FOX, size=.75, coat=(128, 132, 146))."""

from animals import *
from birds import *


def fox():
    return beast("fox", **FOX)


def robin():
    return bird("robin", **ROBIN)
