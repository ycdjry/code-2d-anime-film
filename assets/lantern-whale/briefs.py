"""What the background painter is asked for.  python briefs.py town roofs   queues these (no names: all of them) and starts the painter in the background.

One brief = view + what stands where, near to far + light and its direction + palette + mood. STYLE is added to every one,
so the whole film looks painted by one hand. Leave room where the character will be: say "open and empty"."""

import sys

STYLE = " Hand-painted background art from a 1990s Japanese animated feature film, opaque poster colour on paper, no outlines, no characters, no people, no animals. Snow and trees built from many small brush dabs, visible brushwork, natural colour variation, soft misty depth."


def brief(text, seed, w=1152, h=640, style=STYLE, **k):
    return dict(prompt=text + style, seed=seed, w=w, h=h, **k)


BRIEFS = {
    # c01: the whale crosses in front of the mountain, above the roofs
    "town": brief(
        "Wide view on a clear winter night. An immense snow-covered mountain rises in the middle and right of the picture, its ridges pale blue in moonlight that comes from the upper left, its shadowed faces deep indigo. At its foot, across the bottom quarter of the picture, lies a small old town of wooden houses with thick snow on their steep roofs, dozens of tiny warm yellow windows, a few amber lamps in the lanes, thin chimney smoke, slender dark fir trees between the houses. Above, a vast deep blue night sky, open and empty, with a few small stars and a soft pale haze where the sky meets the mountain. Deep ultramarine, teal and pale blue with small touches of warm amber. Silent, cold, peaceful, immense.",
        3,
    ),
    # c02: we fly along with it, the roofs slide by below. Wide, because the camera pans over it
    "roofs": brief(
        "High view at night from the height of the chimneys, looking across the snow-covered rooftops of a small old mountain town. Rows of steep wooden roofs under thick soft snow fill the bottom third of the picture from the left edge to the right edge, small warm yellow windows glowing under the eaves, narrow lanes with amber lamps between them, thin smoke from the chimneys, slender dark fir trees. Beyond the roofs, misty fir forest and the lower slopes of a great snow mountain, pale blue in moonlight from the upper left. The upper two thirds are open and empty, dark blue misty night air. Deep ultramarine and teal, pale blue snow, small touches of warm amber. Quiet, cold, cosy.",
        5,
        1536,
        640,
    ),
    # c03: the one dark window. The whale comes in from the left
    "window": brief(
        "Straight frontal view at night of the outside of an old wooden mountain house. The wall of weathered dark brown planks fills the right two thirds of the picture. In it one wide wooden window with crossbars, its glass dark and empty, deep blue, no light inside. Thick soft snow lies on the window sill, and above the window hangs a snow-covered eave with a few small icicles. The left third of the picture, past the corner of the house, is open and empty: dark blue night air, and far below, small and misty, snow-covered roofs with tiny warm lights and the faint pale shape of a snow mountain. Moonlight from the upper left, cold blue shadows. Deep blue, slate and brown. Quiet, lonely, waiting.",
        4,
    ),
    # c04: from under the eave of that house, the whale swims off to the mountain
    "leave": brief(
        "View at night from the window of a house on a hillside, out over a small town in a snowy valley. Close to us on the right edge of the picture stands the dark wooden corner of the house with a snow-covered window sill, and along the top edge runs its dark wooden eave with snow and a few small icicles. Beyond, far below in the bottom third of the picture, the snow-covered roofs of a small old town with many tiny warm yellow windows, slender dark fir trees and thin chimney smoke. Behind the town an immense snow mountain, pale blue in moonlight from the upper left, soft haze at its foot. The middle of the picture is open and empty, deep blue night sky with a few small stars. Deep ultramarine, teal and pale blue with small touches of warm amber. Peaceful, tender, wide.",
        6,
    ),
}


if __name__ == "__main__":
    from run import paint

    paint(BRIEFS, *sys.argv[1:])
